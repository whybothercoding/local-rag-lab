"""What an administrator can learn from the audit log: what was not found, held, or reported as wrong."""
from __future__ import annotations

from statistics import median
from typing import Any

from rag_lab.security.audit import list_events, record
from rag_lab.security.redaction import redact_pii

_STAGES = ("guardrail_latency_ms", "retrieval_latency_ms", "generation_latency_ms")


def flag_answer(user: str, session_id: str, workspace_id: str, question: str, sources: list[str]) -> None:
    """A reader says an answer is wrong. It reaches the admin's list and `make audit-harvest`."""
    record("answer_flagged", workspace_id=workspace_id, session_id=session_id,
           data={"principal": user, "question": redact_pii(question), "citations": sources})


def summary(limit: int = 2000) -> dict[str, Any]:
    """Counts over the most recent questions (the log keeps only the retention period)."""
    decisions = [e for e in list_events(limit=limit, event_type="hitl_decision")]
    flagged = list_events(limit=limit, event_type="answer_flagged")
    traces = [e["data"].get("trace", {}) for e in decisions]
    seconds = [sum(t.get(stage, 0) for stage in _STAGES) / 1000 for t in traces if t]
    return {
        "questions": len(decisions),
        "not_found": [e["data"].get("question", "") for e in decisions if e["data"].get("not_found")],
        "held": sum(bool(e["data"].get("review_reasons")) for e in decisions),
        "flagged": [e["data"].get("question", "") for e in flagged],
        "median_seconds": round(median(seconds), 1) if seconds else None,
        "recent": [{"at": e["ts"][:19], "question": e["data"].get("question", ""), "decision": e["data"].get("decision"),
                    "citations": e["data"].get("citations", []), "trace": e["data"].get("trace", {})}
                   for e in decisions[:10]],
    }
