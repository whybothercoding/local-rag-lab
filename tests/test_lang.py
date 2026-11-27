"""The text layer: folding, words, number detection, chitchat routing and compound questions."""
import json
from pathlib import Path

import pytest

from rag_lab.lang import CHITCHAT_REPLY, NEGATIONS, fold, words
from rag_lab.pipeline.entry import chitchat_node, router_node


def test_folding_ignores_case_and_accents_and_words_drop_underscores():
    assert fold("Café") == fold("CAFE") == "cafe"
    assert words("Do NOT send for_all 2 files") == ["do", "not", "send", "for", "all", "2", "files"]
    assert fold("not") in NEGATIONS


@pytest.mark.parametrize("greeting", ["Hello!", "How are you doing today?", "thank you"])
def test_chitchat_is_routed_and_answered(greeting):
    assert router_node({"sanitized_question": greeting})["intent"] == "chitchat"
    assert chitchat_node({"sanitized_question": greeting})["generation"] == CHITCHAT_REPLY


def test_embedding_router_never_takes_a_real_question():
    """Every golden question that is not chitchat must reach retrieval: a misroute is silent."""
    golden = json.loads((Path(__file__).resolve().parent.parent / "eval" / "golden.json").read_text(encoding="utf-8"))
    questions = {q for c in golden if c.get("expect") != "chitchat" for q in [c["question"], *c.get("history", [])]}
    assert [q for q in questions if router_node({"sanitized_question": q})["intent"] == "chitchat"] == []


# Logs and audit records still mask these identifiers, whatever language surrounds them.
@pytest.mark.parametrize(("text", "placeholder"), [
    ("AHV 756.1234.5678.97", "[REDACTED_AHV]"),
    ("AMKA 15038512347", "[REDACTED_AMKA]"),
    ("Call 044 123 45 67", "[REDACTED_PHONE]"),
    ("+30 694 123 4567", "[REDACTED_PHONE]"),
])
def test_international_personal_data_is_redacted(text, placeholder):
    from rag_lab.security.redaction import redact_pii

    assert placeholder in redact_pii(text), redact_pii(text)


@pytest.mark.parametrize("text", ["Invoice 15038512348", "Submit by 31.03.2026.", "Order 0441234567"])
def test_ordinary_figures_survive_redaction(text):
    from rag_lab.security.redaction import redact_pii

    assert redact_pii(text) == text
