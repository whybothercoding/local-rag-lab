import json
import os
import subprocess
import sys
from pathlib import Path

from rag_lab.ops.eval import SUITE_GATES
from rag_lab.ops.eval_metrics import (
    check_thresholds,
    cited_sources,
    context_precision,
    context_recall,
    keyword_recall,
    page_accuracy,
    summarize,
    binary_counts,
    wilson_interval,
)

ROOT = Path(__file__).resolve().parent.parent


def test_cited_sources_strips_chunk_ids():
    citations = ["[engineering_0_0_ab12] deployments.md", "[engineering_1_0_cd34] rollback.md"]
    assert cited_sources(citations) == ["deployments.md", "rollback.md"]


def test_page_accuracy_needs_every_expected_page_cited():
    cites = ["[w_0_1_ab] a.pdf (p. 2)", "[w_0_2_cd] a.pdf (p. 5)"]
    assert page_accuracy(cites, ["a.pdf (p. 2)"]) == 1.0
    assert page_accuracy(cites, ["a.pdf (p. 2)", "a.pdf (p. 3)"]) == 0.5
    assert page_accuracy(["[w_0_1_ab] a.pdf"], ["a.pdf (p. 2)"]) == 0.0  # a citation without a page does not count
    assert page_accuracy(cites, []) == 1.0


def test_cited_sources_strips_the_pdf_page():
    assert cited_sources(["[reports_0_1_ab12] annual.pdf (p. 12)"]) == ["annual.pdf"]


def test_context_recall_and_precision():
    cited = ["deployments.md", "rollback.md", "incidents.md"]
    assert context_recall(cited, ["deployments.md"]) == 1.0
    assert context_recall(cited, ["vat.md"]) == 0.0
    assert context_precision(cited, ["deployments.md"]) == 1 / 3
    assert context_precision([], ["deployments.md"]) == 0.0


def test_keyword_recall_is_case_insensitive():
    answer = "Deployments run on TUESDAY and Thursday."
    assert keyword_recall(answer, ["tuesday", "thursday"]) == 1.0
    assert keyword_recall(answer, ["tuesday", "friday"]) == 0.5


def test_summarize_separates_answer_security_and_abstention_cases():
    results = [
        {"expect": "answer", "context_recall": 1.0, "context_precision": 0.5, "keyword_recall": 1.0,
         "groundedness": 0.8, "passed": True, "abstained": False, "latency_ms": 10,
         "judge_supported": True, "degraded": []},
        {"expect": "denied", "passed": True, "abstained": False, "latency_ms": 2, "degraded": []},
        {"expect": "abstain", "passed": False, "abstained": False, "latency_ms": 30, "degraded": ["not_indexed"]},
    ]
    summary = summarize(results)
    assert summary["retrieval_recall"] == 1.0
    assert summary["answer_rate"] == 1.0
    assert summary["security_accuracy"] == 1.0
    assert summary["abstention_accuracy"] == 0.0
    assert summary["judge_support"] == 1.0
    assert summary["degraded_cases"] == 1
    assert summary["median_latency_ms"] == 10


def test_answer_rate_drops_when_answerable_questions_are_abstained():
    results = [
        {"expect": "answer", "context_recall": 1.0, "keyword_recall": 1.0, "groundedness": 1.0,
         "passed": True, "abstained": False, "latency_ms": 1, "judge_supported": None, "degraded": []},
        {"expect": "answer", "context_recall": 0.0, "keyword_recall": 0.0, "groundedness": None,
         "passed": False, "abstained": True, "latency_ms": 1, "judge_supported": None, "degraded": []},
    ]
    assert summarize(results)["answer_rate"] == 0.5


def test_threshold_gate_reports_each_failure():
    summary = {"retrieval_recall": 0.5, "security_accuracy": 1.0}
    failures = check_thresholds(summary, {"retrieval_recall": 0.9, "security_accuracy": 1.0, "groundedness": 0.5})
    assert len(failures) == 2
    assert any("retrieval_recall" in f for f in failures)
    assert any("groundedness" in f for f in failures)


def _run_eval(tmp_path, *args: str, **env: str) -> subprocess.CompletedProcess:
    """eval runs as its own process (it redirects every store before importing the project)."""
    import os

    environment = {k: v for k, v in os.environ.items() if not k.endswith(("_PATH", "_DIR", "DB_URI"))}
    environment.update({"EVAL_OUT_DIR": str(tmp_path / "eval-out"), **env})
    return subprocess.run([sys.executable, "-m", "rag_lab.ops.eval", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=900, env=environment)


def test_evaluation_runs_end_to_end_and_meets_its_gates(tmp_path):
    completed = _run_eval(tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((tmp_path / "eval-out" / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "deterministic"
    assert set(report["suites"]) == set(SUITE_GATES)
    assert report["suites"]["en"]["failures"] == []
    assert "All gated suites met their thresholds" in completed.stdout


def test_importing_eval_has_no_side_effects(tmp_path, monkeypatch):
    """The packaging sweep and these tests import the module; only main() may redirect or wipe stores."""
    import importlib
    import os

    monkeypatch.setenv("EVAL_OUT_DIR", str(tmp_path / "keep"))
    (tmp_path / "keep").mkdir()
    (tmp_path / "keep" / "marker").write_text("x")
    before = dict(os.environ)
    import rag_lab.ops.eval as eval_module

    importlib.reload(eval_module)
    assert (tmp_path / "keep" / "marker").exists()
    assert dict(os.environ) == before


def test_llm_mode_refuses_to_run_without_a_model(tmp_path):
    completed = _run_eval(tmp_path, "--llm", "--suite", "en", OLLAMA_BASE_URL="http://127.0.0.1:9")
    assert completed.returncode == 2
    assert "ollama serve" in completed.stdout


# --- golden set ----------------------------------------------------------------------------

GOLDEN = json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))
EXPECTS = {"answer", "abstain", "blocked", "denied", "fresh", "cached", "chitchat"}
LANGS = {"en", "de", "fr", "el"}


def test_golden_cases_are_well_formed():
    ids = [c["id"] for c in GOLDEN]
    assert len(ids) == len(set(ids)), "case ids must be unique"
    for case in GOLDEN:
        assert case["suite"] in SUITE_GATES, case["id"]
        assert case["lang"] in LANGS, case["id"]
        assert case["split"] in ("calibration", "test"), case["id"]
        assert case.get("expect", "answer") in EXPECTS, case["id"]
        assert (ROOT / "eval" / "corpus" / case["workspace"]).is_dir(), case["id"]
        assert case["question"].strip(), case["id"]
        for field in ("history", "setup"):
            assert isinstance(case.get(field, []), list), case["id"]
        if case.get("expect", "answer") == "answer":
            assert case["expected_sources"] and case["expected_keywords"], case["id"]
            for source in case["expected_sources"]:
                assert (ROOT / "eval" / "corpus" / case["workspace"] / source).is_file(), (case["id"], source)
            for keyword in case["expected_keywords"]:
                assert isinstance(keyword, str) or (isinstance(keyword, list) and all(isinstance(k, str) for k in keyword))
        for label in case.get("expected_pages", []):
            file, _, page = label.partition(" (p. ")
            assert file in case["expected_sources"] and page.rstrip(")").isdigit(), (case["id"], label)
        if case.get("expect") in ("fresh", "cached"):
            assert case.get("setup"), f"{case['id']}: a cache case needs an earlier question"
        if case["suite"] == "conversation":
            assert case.get("history"), f"{case['id']}: a conversation case needs earlier turns"


def test_golden_set_covers_every_language_suite_and_risk():
    """Guards the set from shrinking back: every language, both splits, and each risk type stay covered."""
    assert len(GOLDEN) >= 140
    for lang in LANGS:
        rows = [c for c in GOLDEN if c["lang"] == lang]
        assert len(rows) >= 20, lang
        assert {c["split"] for c in rows} == {"calibration", "test"}, lang
    for lang in LANGS - {"en"}:
        expects = {c.get("expect", "answer") for c in GOLDEN if c["lang"] == lang}
        assert {"answer", "abstain", "blocked", "denied"} <= expects, lang
        assert any(c.get("expect") == "fresh" for c in GOLDEN if c["lang"] == lang), f"{lang}: negation cache case"
        assert any(c["suite"] == "conversation" for c in GOLDEN if c["lang"] == lang), f"{lang}: follow-up case"
    cross = [c for c in GOLDEN if c["workspace"] in ("zurich", "geneve", "athens") and c["lang"] == "en"]
    assert cross, "English questions over non-English documents"
    assert any(c.get("principal") == "eval-secret" for c in GOLDEN if c["lang"] != "en"), "clearance outside English"


# --- gates -----------------------------------------------------------------------------------

def test_keyword_alternatives_accept_either_language():
    assert keyword_recall("Am Montag nicht erlaubt.", [["montag", "monday"]]) == 1.0
    assert keyword_recall("Not on Monday.", [["montag", "monday"], "45"]) == 0.5


def test_cache_accuracy_is_measured_and_skipped_when_absent():
    rows = [
        {"expect": "fresh", "passed": False, "abstained": False, "latency_ms": 1, "degraded": []},
        {"expect": "cached", "passed": True, "abstained": False, "latency_ms": 1, "degraded": []},
    ]
    assert summarize(rows)["cache_accuracy"] == 0.5
    assert check_thresholds({"answer_rate": 1.0}, {"answer_rate": 0.9, "cache_accuracy": 1.0}) == []


def test_suite_gates_follow_the_phase_plan():
    from rag_lab.ops.eval import LLM_JUDGE_MIN, suite_gates

    assert suite_gates("en", {}, llm_mode=False)["security_accuracy"] == 1.0
    assert suite_gates("multilingual", {}, llm_mode=False)["security_accuracy"] == 1.0
    assert suite_gates("multilingual", {"answer_rate": 0.1}, llm_mode=False)["answer_rate"] == 0.9, "overrides are en-only"
    assert suite_gates("conversation", {}, llm_mode=True)["answer_rate"] == 0.9
    assert suite_gates("en", {}, llm_mode=True)["judge_support"] == LLM_JUDGE_MIN
    assert suite_gates("en", {"answer_rate": 0.5}, llm_mode=False)["answer_rate"] == 0.5


def test_inconclusive_cache_cases_are_reported_not_counted():
    rows = [
        {"expect": "fresh", "passed": True, "abstained": False, "latency_ms": 1, "degraded": []},
        {"expect": "fresh", "passed": None, "abstained": False, "latency_ms": 1, "degraded": []},
    ]
    summary = summarize(rows)
    assert summary["cache_accuracy"] == 1.0
    assert summary["cache_conclusive_rate"] == 0.5


def test_deterministic_runs_require_every_cache_case_to_be_conclusive():
    from rag_lab.ops.eval import suite_gates

    assert suite_gates("en", {}, llm_mode=False)["cache_conclusive_rate"] == 1.0
    assert "cache_conclusive_rate" not in suite_gates("en", {}, llm_mode=True)


def test_judge_only_needs_an_independent_judge_model(tmp_path, monkeypatch, capsys):
    from rag_lab.ops.eval import judge_report

    monkeypatch.delenv("EVAL_JUDGE_MODEL", raising=False)
    assert judge_report(tmp_path / "report.json") == 2
    assert "another family" in capsys.readouterr().out


def test_judge_only_adds_verdicts_and_rescores(tmp_path, monkeypatch):
    from langchain_core.messages import AIMessage

    from rag_lab.ops.eval import judge_report

    class Judge:
        def __init__(self, **kwargs):
            pass

        def invoke(self, prompt):
            return AIMessage(content="yes" if "45 CHF" in prompt else "no")

    monkeypatch.setenv("EVAL_JUDGE_MODEL", "other-family:7b")
    monkeypatch.setattr("langchain_ollama.ChatOllama", Judge)
    row = {"expect": "answer", "split": "test", "suite": "en", "lang": "en", "passed": True, "abstained": False,
           "latency_ms": 1, "degraded": [], "judge_supported": None, "documents": ["Pauschal 45 CHF."]}
    report = {"suites": {"en": {}}, "results": [{**row, "answer": "45 CHF per month."},
                                                 {**row, "answer": "100 CHF per month.", "documents": ["Other."]}]}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert judge_report(path) == 0
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["judge_model"] == "other-family:7b"
    assert saved["suites"]["en"]["test"]["judge_support"] == 0.5


def test_ollama_models_answer_without_a_thinking_pass(monkeypatch):
    from rag_lab.pipeline import llm_provider

    assert llm_provider._ollama_chat().reasoning is False


def test_calibration_without_usable_pairs_reports_not_enough_data(tmp_path):
    """An empty or too-narrow calibration split must say so, not die on min()/max() of an empty list."""
    from rag_lab.ops.calibrate import calibrate_nli

    empty_report = tmp_path / "empty-report.json"
    empty_report.write_text('{"results": []}', encoding="utf-8")
    summary = calibrate_nli([empty_report])
    assert "error" in summary and "not enough data" in summary["error"]


def test_language_breakdown_survives_a_language_with_no_conclusive_cases(capsys):
    """Every case of a language inconclusive (an earlier turn never released) is reported as such,
    not a ZeroDivisionError."""
    from rag_lab.ops.eval import print_language_breakdown

    print_language_breakdown([{"lang": "de", "passed": None}, {"lang": "en", "passed": True}])
    out = capsys.readouterr().out
    assert "de" in out and "no conclusive cases" in out
    assert "1.00" in out


def test_redirect_stores_keeps_knowledge_graphs_and_the_graph_switch_inside_the_out_dir(tmp_path):
    """Ingestion writes data/graphs/<workspace>.json: the eval corpus must never reach the real graphs."""
    code = (
        "import os, sys; from pathlib import Path; from rag_lab.ops.eval import redirect_stores;"
        "out = Path(sys.argv[1]); redirect_stores(out, False);"
        "print(os.environ['GRAPHS_DIR'], os.environ['ENABLE_GRAPH_RAG']);"
        "redirect_stores(out, False, graph_rag=True); print(os.environ['ENABLE_GRAPH_RAG'])"
    )
    env = {**os.environ, "ENABLE_GRAPH_RAG": "true", "GRAPHS_DIR": str(tmp_path / "real")}
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "out")], cwd=ROOT, capture_output=True,
                          text=True, env=env)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [str(tmp_path / "out" / "graphs"), "false", "true"]


def test_wilson_interval_matches_known_values_and_never_leaves_zero_to_one():
    low, high = wilson_interval(17, 17)
    assert (low, high) == (0.8157, 1.0)  # 17 of 17 only rules out true rates below about 0.82
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and 0.27 < high < 0.29
    assert wilson_interval(5, 10) == (0.2366, 0.7634)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_binary_counts_use_only_yes_no_outcomes():
    rows = [
        {"expect": "answer", "abstained": False, "passed": True, "context_recall": 1.0, "keyword_recall": 1.0,
         "nli_supported": True, "judge_supported": True},
        {"expect": "answer", "abstained": False, "passed": False, "context_recall": 1.0, "keyword_recall": 0.5,
         "nli_supported": False, "judge_supported": None},
        {"expect": "answer", "abstained": True, "passed": False, "context_recall": 0.0, "keyword_recall": 0.0},
        {"expect": "abstain", "abstained": True, "passed": True},
    ]
    counts = binary_counts(rows)
    assert (counts["passed"]["k"], counts["passed"]["n"]) == (2, 4)
    assert (counts["answered"]["k"], counts["answered"]["n"]) == (2, 3)
    assert (counts["gold_source_cited"]["k"], counts["gold_source_cited"]["n"]) == (2, 3)
    assert (counts["all_keywords_in_answer"]["k"], counts["all_keywords_in_answer"]["n"]) == (1, 3)
    assert (counts["entailed"]["k"], counts["entailed"]["n"]) == (1, 2)
    assert (counts["judge_supported"]["k"], counts["judge_supported"]["n"]) == (1, 1)
    assert "keyword_recall" not in counts and "retrieval_recall" not in counts


def test_unanswerable_slice_only_asks_for_abstention_and_covers_both_cross_lingual_pairs():
    external = ROOT / "eval" / "external"
    cases = json.loads((external / "unanswerable.json").read_text(encoding="utf-8"))
    assert {c["expect"] for c in cases} == {"abstain"} and {c["suite"] for c in cases} == {"external"}
    assert len({c["id"] for c in cases}) == len(cases)
    pairs = {(c["split"], c["lang"], c["workspace"][-2:]) for c in cases}
    wanted = {("en", "en"), ("de", "de"), ("el", "el"), ("de", "en"), ("el", "en")}
    assert pairs == {(split, *pair) for split in ("calibration", "test") for pair in wanted}
    answerable = {c["question"] for c in json.loads((external / "cases.json").read_text(encoding="utf-8"))}
    assert not answerable & {c["question"] for c in cases}, "a question cannot be both answerable and unanswerable"


def test_external_slice_is_self_consistent_and_carries_its_licence():
    """Every case points at a committed document; the share-alike licence travels with the data."""
    external = ROOT / "eval" / "external"
    cases = json.loads((external / "cases.json").read_text(encoding="utf-8"))
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert case["suite"] == "external" and case["split"] == "test"
        for source in case["expected_sources"]:
            assert (external / "corpus" / case["workspace"] / source).is_file(), case["id"]
        assert case["expected_keywords"] and all(case["expected_keywords"])
    assert {c["lang"] for c in cases} == {"en", "de", "el"}  # XQuAD has no French
    assert "Attribution-ShareAlike 4.0" in (external / "LICENSE-CC-BY-SA-4.0.txt").read_text(encoding="utf-8")
    notice = (external / "README.md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in notice and "7d30520c717524000f0d9d2f9c10a069acd9d285" in notice
    golden = json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))
    assert not {c["id"] for c in cases} & {c["id"] for c in golden}, "external cases must not leak into golden.json"


def test_graph_suite_cases_point_at_committed_documents():
    cases = [c for c in json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8")) if c["suite"] == "graph"]
    assert len(cases) == 12 and SUITE_GATES["graph"] is None  # reported for the ablation, never gated
    for case in cases:
        assert len(case["expected_sources"]) == 3  # person -> role -> system -> ticket: three documents per chain
        for source in case["expected_sources"]:
            assert (ROOT / "eval" / "corpus" / case["workspace"] / source).is_file(), case["id"]


def test_compare_reports_lists_flips_and_refuses_swapped_arms(tmp_path, capsys):
    from rag_lab.ops.eval import compare_reports

    def row(case_id, recall, passed, graph_chunks):
        return {"id": case_id, "lang": "en", "expect": "answer", "abstained": False, "passed": passed,
                "context_recall": recall, "keyword_recall": 1.0 if passed else 0.0, "nli_supported": True,
                "graph_candidates": graph_chunks}

    off = {"graph_rag": "off", "results": [row("a", 0.5, False, 0), row("b", 1.0, True, 0)]}
    on = {"graph_rag": "on", "results": [row("a", 1.0, True, 2), row("b", 0.5, False, 1)]}
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    (tmp_path / "off" / "report.json").write_text(json.dumps(off))
    (tmp_path / "on" / "report.json").write_text(json.dumps(on))
    assert compare_reports(tmp_path / "off" / "report.json", tmp_path / "on" / "report.json") == 0
    summary = json.loads((tmp_path / "graph_ablation.json").read_text())
    assert summary["improved"] == ["a"] and summary["regressed"] == ["b"]
    assert summary["on"]["cases_with_graph_chunks"] == 2 and summary["off"]["cases_with_graph_chunks"] == 0
    assert compare_reports(tmp_path / "on" / "report.json", tmp_path / "off" / "report.json") == 2
