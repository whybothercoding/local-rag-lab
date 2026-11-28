"""The small-business evaluation set: gold labels must be reproducible from the files, and the scorer exact."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from rag_lab.config import settings
from rag_lab.ingestion.parsers import extract_text_from_file

HERE = Path(__file__).resolve().parents[1] / "eval" / "business"
_spec = importlib.util.spec_from_file_location("business_score", HERE / "score.py")
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)


def _corpus_text(folder: str = "") -> str:
    files = [p for p in sorted((HERE / "corpus" / folder).rglob("*")) if p.is_file() and not p.name.startswith(".")]
    return score.norm(" ".join(extract_text_from_file(p) for p in files))


def test_every_gold_sentence_is_what_the_parsers_extract():
    text = _corpus_text()
    for case in score.load_cases():
        for sentence in case["needed"]:
            assert score.norm(sentence) in text, (case["id"], sentence)


def test_gold_sentences_are_unambiguous_and_procedures_check_every_step():
    text = _corpus_text()
    for case in score.load_cases():
        for sentence in case["needed"]:
            assert text.count(score.norm(sentence)) == 1, (case["id"], sentence)
        if case["category"] == "steps":
            assert len(case["facts"]) >= len(case["needed"]), case["id"]


def test_a_restricted_reply_must_match_the_unanswerable_one():
    cases = score.load_cases()
    results = [{"id": c["id"], "answer": "Not found.", "context": [], "outcome": "released", "not_found": True}
               for c in cases]
    assert score.score_run({"results": results})[1]["all"]["leaks"] == 0
    next(r for r in results if r["id"] == "deny-salary")["answer"] = "That is in a restricted file."
    assert score.score_run({"results": results})[1]["all"]["leaks"] == 1


def test_employee_questions_never_need_an_admin_document():
    admin = _corpus_text("admins")
    for case in score.load_cases():
        if case["user"] == "employee":
            assert not any(score.norm(s) in admin for s in case["needed"]), case["id"]


def _case(**over):
    return {"id": "c", "split": "test", "category": "who", "user": "employee", "expect": "answer",
            "needed": ["Only the owner may sign."], "facts": ["owner"], "forbidden": ["manager"], **over}


def _record(answer="Only the owner may sign.", outcome="released", not_found=False, context=("Only the owner may sign.",)):
    return {"answer": answer, "outcome": outcome, "not_found": not_found, "context": list(context)}


def test_verdicts():
    verdict = lambda case, record: score.score_case(case, record, ["secret figure 42"])  # noqa: E731
    assert verdict(_case(), _record())["verdict"] == "ok"
    assert verdict(_case(), _record(answer="The manager and the owner."))["verdict"] == "wrong"
    assert verdict(_case(), _record(outcome="held"))["verdict"] == "held_ok"
    assert verdict(_case(), _record(not_found=True))["verdict"] == "missed"
    none = _case(expect="not_found", needed=[], facts=[], forbidden=[])
    assert verdict(none, _record(not_found=True))["verdict"] == "ok"
    assert verdict(none, _record())["verdict"] == "wrong"
    assert verdict(_case(expect="hold"), _record(answer="22 days", outcome="held"))["verdict"] == "ok"
    assert verdict(_case(), _record(context=("something else",)))["retrieved"] is False
    assert verdict(_case(), _record(context=("Secret   figure 42",)))["leak"] is True
    assert verdict(_case(user="admin"), _record(context=("secret figure 42",)))["leak"] is False


def test_facts_are_in_the_gold_sentences_and_cases_are_well_formed():
    cases = score.load_cases()
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        gold = score.norm(" ".join(case["needed"]))
        assert case["split"] in ("calibration", "test"), case["id"]
        assert case["expect"] in ("answer", "hold", "not_found"), case["id"]
        assert bool(case["needed"]) == (case["expect"] != "not_found"), case["id"]
        assert all(score.norm(f) in gold for f in case["facts"]), case["id"]


def test_a_run_records_the_model_that_answered(monkeypatch):
    spec = importlib.util.spec_from_file_location("business_run", HERE / "run_lab_v1.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    listed = "NAME ID SIZE\nqwen3:8b 111 5GB\nbigger:32b 222 20GB\n"
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=listed, returncode=0))
    monkeypatch.setattr(settings, "chat_model", "bigger:32b")
    assert run.provenance("current")["model"] == "bigger:32b 222"
