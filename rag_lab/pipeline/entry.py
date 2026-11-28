"""Entry stages: identity, intent routing, chitchat."""
from __future__ import annotations

from typing import Any
import time

from rag_lab.security.access import account_id
from rag_lab.security.access import authorize
from rag_lab.security.access import get_user_clearance
from rag_lab.security.access import verify_token
from rag_lab.security.audit import record as audit_record
from rag_lab.security.redaction import redact_pii

from rag_lab.pipeline.state import ACCESS_DENIED_MESSAGE, StateInput
from rag_lab.lang import CHITCHAT_PHRASES, CHITCHAT_REPLY, CHITCHAT_WORDS, words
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
        "quotes": [],
        "intent": "",
        "is_safe": True,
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
        return {
            "is_safe": False,
            "question": denied_query,
            "generation": ACCESS_DENIED_MESSAGE,
            "sanitized_question": denied_query,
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
        "principal_uid": account_id(principal),
        "principal_clearance": get_user_clearance(principal),
        "asked_question": sanitized,
        "original_question": sanitized,
        "sanitized_question": sanitized,
        "telemetry": telemetry,
        "quotes": [],
        # A conversation reuses its thread: no question carries over another's notes.
        "degraded": [],
    }


def router_node(state: StateInput) -> dict[str, Any]:
    tokens = words(state.get("sanitized_question", ""))
    cleaned = " ".join(tokens)
    if any(phrase in cleaned for phrase in CHITCHAT_PHRASES):
        return {"intent": "chitchat"}
    domain_terms = _content_terms(cleaned) - CHITCHAT_WORDS
    if any(w in CHITCHAT_WORDS for w in tokens) and not domain_terms:
        return {"intent": "chitchat"}
    return {"intent": "rag"}


def chitchat_node(state: StateInput) -> dict[str, Any]:
    audit_record(
        "chitchat",
        workspace_id=state.get("workspace_id", "default"),
        session_id=state.get("session_id", ""),
        data={"query": state.get("sanitized_question", "")},
    )
    return {
        "generation": CHITCHAT_REPLY,
    }
