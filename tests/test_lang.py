"""The text layer: folding, words, number detection, chitchat routing and compound questions."""
import json
from pathlib import Path

import pytest

from rag_lab.lang import CHITCHAT_REPLY, NEGATIONS, fold, strip_attribution, words
from rag_lab.pipeline.entry import chitchat_node, router_node
from rag_lab.pipeline.text import _keywords, _numbers, _stem_variants, _unsupported_numbers


def test_folding_ignores_case_and_accents_and_words_drop_underscores():
    assert fold("Café") == fold("CAFE") == "cafe"
    assert words("Do NOT send for_all 2 files") == ["do", "not", "send", "for", "all", "2", "files"]
    assert fold("not") in NEGATIONS


def test_attribution_is_stripped_so_only_the_claim_is_judged():
    assert strip_attribution("According to the documents, the SLA is 5 minutes.") == "The SLA is 5 minutes."


def test_number_words_count_as_figures_but_one_does_not():
    assert _numbers("seventy days") >= {"70"}
    assert _unsupported_numbers("One request is needed.", ["A request is needed."], "") == set()
    assert _unsupported_numbers("It takes eight days.", ["The notice is 7 days."], "") == {"8"}
    assert _unsupported_numbers("It takes seven days.", ["The notice is 7 days."], "") == set()


def test_keywords_and_stems():
    keywords = _keywords("How many days of remote work are allowed?")
    assert "remote" in keywords and "how" not in keywords
    assert "flight" in _stem_variants(["flights"])


@pytest.mark.parametrize("greeting", ["Hello!", "How are you doing today?", "thank you"])
def test_chitchat_is_routed_and_answered(greeting):
    assert router_node({"sanitized_question": greeting})["intent"] == "chitchat"
    assert chitchat_node({"sanitized_question": greeting})["generation"] == CHITCHAT_REPLY


def test_embedding_router_never_takes_a_real_question():
    """Every golden question that is not chitchat must reach retrieval: a misroute is silent."""
    golden = json.loads((Path(__file__).resolve().parent.parent / "eval" / "golden.json").read_text(encoding="utf-8"))
    questions = {q for c in golden if c.get("expect") != "chitchat" for q in [c["question"], *c.get("history", [])]}
    assert [q for q in questions if router_node({"sanitized_question": q})["intent"] == "chitchat"] == []


@pytest.mark.parametrize(("question", "parts"), [
    ("What is the office dress code, and how long is the rollback SLA?", 2),
    ("Are deployments on Tuesday and Thursday?", 0),   # one part has no two content words: not compound
    ("What is the rollback SLA?", 0),
])
def test_compound_questions_split_into_answerable_parts(question, parts):
    from rag_lab.pipeline.retrieval import _question_parts

    assert len(_question_parts(question)) == parts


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
