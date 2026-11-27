import json
import os
import subprocess
import sys
from pathlib import Path

from rag_lab.ops.eval import SUITE_GATES
from rag_lab.ops.eval_metrics import keyword_recall

ROOT = Path(__file__).resolve().parent.parent


def test_keyword_recall_is_case_insensitive():
    answer = "Deployments run on TUESDAY and Thursday."
    assert keyword_recall(answer, ["tuesday", "thursday"]) == 1.0
    assert keyword_recall(answer, ["tuesday", "friday"]) == 0.5


def _run_eval(tmp_path, *args: str, **env: str) -> subprocess.CompletedProcess:
    """eval runs as its own process (it redirects every store before importing the project)."""

    environment = {k: v for k, v in os.environ.items() if not k.endswith(("_PATH", "_DIR", "DB_URI"))}
    environment.update({"EVAL_OUT_DIR": str(tmp_path / "eval-out"), **env})
    return subprocess.run([sys.executable, "-m", "rag_lab.ops.eval", *args], cwd=ROOT, capture_output=True,
                          text=True, timeout=900, env=environment)


def test_evaluation_runs_end_to_end_and_meets_its_gates(tmp_path):
    completed = _run_eval(tmp_path)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads((tmp_path / "eval-out" / "report.json").read_text(encoding="utf-8"))
    assert report["mode"] == "stand-in"
    assert set(report["suites"]) == set(SUITE_GATES)
    assert report["suites"]["en"]["failures"] == []
    assert "All gated suites met their thresholds" in completed.stdout


def test_importing_eval_has_no_side_effects(tmp_path, monkeypatch):
    """The packaging sweep and these tests import the module; only main() may redirect or wipe stores."""
    import importlib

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
EXPECTS = {"answer", "abstain", "blocked", "denied", "chitchat"}
LANGS = {"en"}


# --- gates -----------------------------------------------------------------------------------

def test_keyword_alternatives_accept_either_language():
    assert keyword_recall("Am Montag nicht erlaubt.", [["montag", "monday"]]) == 1.0
    assert keyword_recall("Not on Monday.", [["montag", "monday"], "45"]) == 0.5


def test_external_slice_is_self_consistent_and_carries_its_licence():
    """Every case points at a committed document; the share-alike licence travels with the data."""
    external = ROOT / "eval" / "external"
    cases = json.loads((external / "cases.json").read_text(encoding="utf-8"))
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert case["suite"] == "external" and case["split"] == "test"
        for source in case["expected_sources"]:
            assert (external / "corpus" / case["workspace"] / "everyone" / source).is_file(), case["id"]
        assert case["expected_keywords"] and all(case["expected_keywords"])
    assert {c["lang"] for c in cases} == {"en"}
    assert "Attribution-ShareAlike 4.0" in (external / "LICENSE-CC-BY-SA-4.0.txt").read_text(encoding="utf-8")
    notice = (external / "README.md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in notice and "7d30520c717524000f0d9d2f9c10a069acd9d285" in notice
    golden = json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))
    assert not {c["id"] for c in cases} & {c["id"] for c in golden}, "external cases must not leak into golden.json"


def test_unanswerable_slice_only_asks_for_abstention():
    external = ROOT / "eval" / "external"
    cases = json.loads((external / "unanswerable.json").read_text(encoding="utf-8"))
    assert {c["expect"] for c in cases} == {"abstain"} and {c["suite"] for c in cases} == {"external"}
    assert len({c["id"] for c in cases}) == len(cases)
    answerable = {c["question"] for c in json.loads((external / "cases.json").read_text(encoding="utf-8"))}
    assert not answerable & {c["question"] for c in cases}, "a question cannot be both answerable and unanswerable"
