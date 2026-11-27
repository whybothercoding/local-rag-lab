"""Entry stages: identity and injection guardrail, intent routing, chitchat."""
from __future__ import annotations

from typing import Any
import math
import time

from rag_lab.security.access import authorize
from rag_lab.security.access import get_user_clearance
from rag_lab.security.access import verify_token
from rag_lab.security.audit import record as audit_record
from rag_lab.security.context_sanitizer import scan_user_input
from rag_lab.security.redaction import redact_pii

from rag_lab.pipeline.state import StateInput
from rag_lab.config import settings
from rag_lab.lang import (
    CHITCHAT_EXAMPLES,
    CHITCHAT_PHRASES,
    CHITCHAT_WORDS,
    access_denied_reply,
    chitchat_reply,
    detect_language,
    security_violation_reply,
    words,
)
from rag_lab.retrieval.embedding_provider import embedding_fingerprint, get_embedding_model
from rag_lab.pipeline.text import _content_terms


def prepare_pipeline_input(
    *,
    question: str,
    principal_token: str,
    workspace_id: str = "default",
    session_id: str = "",
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a sanitized initial input payload for the LangGraph pipeline.

    Redacts PII immediately so that LangGraph's initial checkpoint write never
    persists raw PII, regardless of which caller or entry point submits the query.
    """
    redacted = redact_pii(question)
    payload: dict[str, Any] = {
        "workspace_id": workspace_id,
        "session_id": session_id,
        "principal_token": principal_token,
        "question": redacted,
        "original_question": redacted,
        "sanitized_question": "",
        "documents": [],
        "citations": [],
        "generation": "",
        "intent": "",
        "is_safe": True,
        "grade_status": "",
        "hallucination_status": "",
        "relevance_status": "",
        "retry_count": 0,
        "generation_retry_count": 0,
        "grader_feedback": "",
        "telemetry": {},
        **kwargs,
    }
    payload["question"] = redacted
    payload["original_question"] = redacted
    return payload


def guardrail_input_node(state: StateInput) -> dict[str, Any]:
    # Callers should pass redacted input (e.g. via prepare_pipeline_input), but this node
    # also enforces redaction and updates state['question'] so unredacted input cannot persist.
    t0 = time.perf_counter()
    raw = state.get("question", "")
    ws_id = state.get("workspace_id", "default")
    session_id = state.get("session_id", "")
    # Identity comes only from a signed session token. A bare name in the input is ignored.
    principal = verify_token(str(state.get("principal_token", "")))
    telemetry = dict(state.get("telemetry", {}))

    # Authorization comes first: unauthorized callers get no processing and no retrieval.
    if not authorize(principal, ws_id, "query"):
        denied_query = redact_pii(raw)
        audit_record(
            "access_denied",
            workspace_id=ws_id,
            session_id=session_id,
            data={"principal": principal, "permission": "query", "query": denied_query},
        )
        user_lang = detect_language(denied_query)
        return {
            "is_safe": False,
            "question": denied_query,
            "generation": access_denied_reply(user_lang),
            "sanitized_question": denied_query,
            "telemetry": telemetry,
        }

    # Same pattern set as retrieved documents, after Unicode and whitespace normalization.
    input_safe, injection_reason = scan_user_input(raw)
    if not input_safe:
        telemetry["guardrail_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        safe_query = redact_pii(raw)
        audit_record(
            "query_received",
            workspace_id=ws_id,
            session_id=session_id,
            data={"status": "blocked", "reason": "prompt_injection", "pattern": injection_reason, "query": safe_query},
        )
        user_lang = detect_language(safe_query)
        return {
            "is_safe": False,
            "question": safe_query,
            "generation": security_violation_reply(user_lang),
            "sanitized_question": safe_query,
            "telemetry": telemetry,
        }

    sanitized = redact_pii(raw)
    audit_record(
        "query_received",
        workspace_id=ws_id,
        session_id=session_id,
        data={"status": "accepted", "query": sanitized},
    )

    telemetry["guardrail_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "is_safe": True,
        "question": sanitized,
        "principal": principal,
        "principal_clearance": get_user_clearance(principal),
        "asked_question": sanitized,
        "original_question": sanitized,
        "sanitized_question": sanitized,
        "telemetry": telemetry,
        # A conversation reuses its thread: every question starts with full retry budgets and no carried-over notes.
        "retry_count": 0,
        "generation_retry_count": 0,
        "grader_feedback": "",
        "degraded": [],
        "dropped_chunks": [],
    }


def router_node(state: StateInput) -> dict[str, Any]:
    tokens = words(state.get("sanitized_question", ""))
    cleaned = " ".join(tokens)
    if any(phrase in cleaned for phrase in CHITCHAT_PHRASES):
        return {"intent": "chitchat"}
    domain_terms = _content_terms(cleaned) - CHITCHAT_WORDS
    if any(w in CHITCHAT_WORDS for w in tokens) and not domain_terms:
        return {"intent": "chitchat"}
    # Greetings and thanks the word lists miss ("How are you doing today?", "Τι κάνεις σήμερα;"): only short
    # questions, and only when they sit as close to a chitchat example as calibrated. A real question routed
    # here would get the canned reply and never reach retrieval, so the threshold leaves a wide margin.
    if len(domain_terms) <= 3 and _chitchat_similarity(state.get("sanitized_question", "")) >= settings.chitchat_min_similarity:
        return {"intent": "chitchat"}
    return {"intent": "rag"}


_EXAMPLE_VECTORS: dict[str, list[list[float]]] = {}


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    norm = math.sqrt(sum(a * a for a in vec_a)) * math.sqrt(sum(b * b for b in vec_b))
    return sum(a * b for a, b in zip(vec_a, vec_b)) / norm if norm > 0.0 else 0.0


def _chitchat_similarity(question: str) -> float:
    if settings.chitchat_min_similarity > 1 or not question.strip():
        return -1.0
    try:
        model = get_embedding_model()
        key = embedding_fingerprint()
        if key not in _EXAMPLE_VECTORS:
            _EXAMPLE_VECTORS[key] = [model.embed_query(t) for t in CHITCHAT_EXAMPLES]
        vector = model.embed_query(question)
    except Exception:
        return -1.0  # no embedder: questions go to retrieval
    return max(_cosine_similarity(vector, example) for example in _EXAMPLE_VECTORS[key])


def chitchat_node(state: StateInput) -> dict[str, Any]:
    audit_record(
        "chitchat",
        workspace_id=state.get("workspace_id", "default"),
        session_id=state.get("session_id", ""),
        data={"query": state.get("sanitized_question", "")},
    )
    return {
        "generation": chitchat_reply(detect_language(state.get("asked_question") or state.get("sanitized_question", ""))),
    }
