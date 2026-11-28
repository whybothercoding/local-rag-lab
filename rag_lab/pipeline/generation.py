"""The answer step: the model picks source lines, and they are shown word for word with where they came from."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from rag_lab.pipeline.quotes import Selection, SelectorUnavailableError, select_quotes
from rag_lab.pipeline.state import ABSTAIN_MESSAGE, SERVICE_UNAVAILABLE_MESSAGE, StateInput
from rag_lab.storage.vector_store import get_vector_store

logger = logging.getLogger("generation")


def _selection_question(state: StateInput) -> str:
    """What the selector is asked. For a follow-up: the user's own words, with the earlier question beside them. The
    standalone form is built to find documents, and its borrowed keywords pull the selection back to the last answer."""
    standalone = state.get("original_question") or state.get("sanitized_question", "")
    asked = state.get("asked_question") or ""
    if not state.get("telemetry", {}).get("contextualized") or not asked:
        return standalone
    earlier = [t["question"] for t in state.get("history", []) if isinstance(t, dict) and t.get("released")]
    return f"{asked} (a follow-up to: {earlier[-1]})" if earlier else standalone


_CITATION = re.compile(r"^\[([^\]]+)\]\s*(.*)$")


def _sourced_quotes(selection: Selection, citations: list[str], ws_id: str) -> tuple[list[dict[str, str]], list[str]]:
    """Each quote with its file, section and date, and a note for every quote another version states differently."""
    parsed = [_CITATION.match(c) for c in citations]
    ids = [m.group(1) if m else "" for m in parsed]
    metas = get_vector_store().metadata_of(ws_id, [i for i in ids if i])
    found, notes = [], []
    for text, (position, section) in zip(selection.quotes, selection.origins):
        match = parsed[position] if position < len(parsed) else None
        meta = metas.get(ids[position], {}) if match else {}
        source = match.group(2) if match else "unknown source"
        found.append({"text": text, "source": source, "section": section, "modified": str(meta.get("modified", ""))})
        other = meta.get("conflicts", {}).get(text)
        if other:
            # Named in a fixed order, so two lines that conflict with each other give one note, not two.
            first, second = sorted((str(meta.get("source", source)), str(other)))
            notes.append(f"conflicting_versions: {first} and {second} state different figures")
    return found, list(dict.fromkeys(notes))


def generate_node(state: StateInput) -> dict[str, Any]:
    """Answer with source lines picked by the model. Nothing is written by the model, so nothing is masked either:
    an address or phone number in a cleared document is what the reader asked for."""
    t0 = time.perf_counter()
    docs = state.get("documents", [])
    citations = list(state.get("citations", []))
    question = _selection_question(state)
    telemetry = dict(state.get("telemetry", {}))
    degraded = list(state.get("degraded", []))
    answer, cited, abstained = ABSTAIN_MESSAGE, [], True
    shown: list[dict[str, str]] = []
    if any(note.startswith("index_outdated") for note in degraded):
        answer = SERVICE_UNAVAILABLE_MESSAGE
        telemetry["answer_unavailable"] = True
    elif docs:
        try:
            selection = select_quotes(question, docs)
        except SelectorUnavailableError as exc:
            logger.warning("Quote selection failed: %s", exc)
            answer = SERVICE_UNAVAILABLE_MESSAGE
            degraded.append("answer_unavailable: the model server could not be asked")
            telemetry["answer_unavailable"] = True
        else:
            telemetry["passages_skipped"] = selection.skipped
            # A cut prompt or a passage left out can hide part of the answer: a person decides.
            if selection.truncated:
                degraded.append("context_truncated: the prompt reached the model's context size")
            if selection.skipped:
                degraded.append(f"context_incomplete: {selection.skipped} passage(s) did not fit the context")
            if selection.quotes:
                answer, abstained = "\n".join(selection.quotes), False
                cited = [citations[i] for i in selection.passages if i < len(citations)]
                shown, notes = _sourced_quotes(selection, citations, state.get("workspace_id", "default"))
                degraded.extend(notes)
    telemetry["abstained"] = abstained
    telemetry["generation_latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return {"generation": answer, "quotes": shown, "citations": cited, "telemetry": telemetry, "degraded": degraded}
