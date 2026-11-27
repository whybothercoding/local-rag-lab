#!/usr/bin/env python3
"""Offline evaluation of the pipeline over a fixed corpus (eval/corpus, eval/golden.json).

By default the answer step uses a stand-in that picks lines by shared words, so the run needs no model server and is
repeatable. It gates only what such a run can honestly measure, on the held-out test split: whether the expected facts
reach the answer step, whether out-of-scope questions are declined by the relevance gate, access refusals and chitchat.
Answer quality is measured with the real model: `--llm` here, and the small-business set (`make eval-business`).

Every store is redirected into eval/out/ before the project is imported: production data is never read or written.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from rag_lab import ROOT  # the package root only: no project module may load before the redirect below
from rag_lab.ops.eval_metrics import check_thresholds, keyword_recall, summarize  # pure functions

EVAL_DIR = ROOT / "eval"
# EVAL_OUT_DIR lets tests and parallel runs keep their stores and report apart from eval/out/.
OUT_DIR = Path(os.environ.get("EVAL_OUT_DIR") or EVAL_DIR / "out")
CORPUS_DIR = EVAL_DIR / "corpus"
GOLDEN_PATH = EVAL_DIR / "golden.json"
# `--external`: a fixed slice of public XQuAD data (eval/external/README.md), reported and never gated.
EXTERNAL_DIR = EVAL_DIR / "external"

# Declining is mostly the model's call now (the relevance cutoff only stops the clearly unrelated), so abstention is
# reported for English and gated only where the cutoff alone must catch it.
_GATES = {"context_recall": 0.9, "security_accuracy": 1.0, "chitchat_accuracy": 1.0}
SUITE_GATES: dict[str, dict[str, float]] = {
    "en": _GATES,
    "conversation": {"context_recall": 0.9},
    # DOCX, XLSX and PDF fixtures: a miss means a parser regression.
    "messy": {"context_recall": 1.0, "abstention_accuracy": 1.0},
    # Near-identical regional files: the only suite where the candidate pool can decide what reaches the answer.
    "stress": {"context_recall": 0.9},
}
WORKSPACES = ("engineering", "finance", "hr", "messy", "stress", "xquad_en")


def redirect_stores(out_dir: Path) -> None:
    """Point every store at out_dir (wiping it). settings is built on its first import, so this must run first."""
    shutil.rmtree(out_dir, ignore_errors=True)
    os.environ["INDEX_PATH"] = str(out_dir / "index.db")
    os.environ["AUDIT_DB_PATH"] = str(out_dir / "audit.db")
    os.environ["ACCESS_POLICY_PATH"] = str(out_dir / "access_policy.json")
    os.environ["ACCESS_KEY_PATH"] = str(out_dir / "access.key")
    os.environ["DATA_KEY_PATH"] = str(out_dir / "data.key")
    os.environ["ANCHOR_PATH"] = str(out_dir / "audit_anchors.jsonl")
    # Throwaway keys belong in out_dir, never in the OS keychain.
    os.environ["KEY_STORE"] = "file"
    os.environ["KEY_ENVELOPE"] = ""
    os.environ["AUDIT_ANCHOR_COPY_DIR"] = ""
    os.environ["DB_URI"] = f"sqlite:///{out_dir / 'unused_checkpoints.db'}"
    if "rag_lab.config" in sys.modules:
        raise RuntimeError("rag_lab.config was imported before the eval stores were redirected")


def seed_policy() -> None:
    """Evaluation accounts need no passwords; they exist only to exercise authorization and clearance.
    "eval-outsider" is deliberately absent: an unknown account is denied."""
    from rag_lab.security.access import save_policy

    save_policy({"users": {
        "eval": {"password_hash": "", "role": "employee", "uid": "eval0001", "token_version": 0},
        "eval-secret": {"password_hash": "", "role": "admin", "uid": "eval0002", "token_version": 0},
    }})


def build_indices(corpus_dir: Path = CORPUS_DIR) -> None:
    from rag_lab.ingestion.ingest import ingest_workspace

    for workspace_dir in sorted(p for p in corpus_dir.iterdir() if p.is_dir()):
        result = ingest_workspace(workspace_dir.name, str(workspace_dir))
        if not result.ok:
            raise SystemExit(f"Indexing failed for '{workspace_dir.name}': {result.error}")


def stand_in_selector(system: str, user: str, transport=None) -> dict:
    """Picks the numbered lines that share the most words with the question. Only this runner and the tests use it."""
    from rag_lab.lang import STOPWORDS, words

    body, question = user.rsplit("\nQuestion: ", 1)
    wanted = set(words(question)) - STOPWORDS
    scored = []
    for line in body.splitlines():
        if line.startswith("[") and "]" in line:
            number, text = line[1:].split("]", 1)
            scored.append((len(wanted & set(words(text))), int(number)))
    best = max((score for score, _ in scored), default=0)
    return {"lines": [n for score, n in scored if score == best and best > 0], "prompt_tokens": 0}


def _ask(engine, case: dict, question: str, thread_id: str) -> dict:
    from rag_lab.pipeline.entry import prepare_pipeline_input
    from rag_lab.security.access import issue_token

    config = {"configurable": {"thread_id": thread_id}}
    inputs = prepare_pipeline_input(workspace_id=case["workspace"], session_id=thread_id,
                                    principal_token=issue_token(case.get("principal", "eval")), question=question)
    for _ in engine.stream(inputs, config=config):
        pass
    state = engine.get_state(config)
    return {**state.values, "_held": bool(state.next)}


def run_case(engine, case: dict) -> dict:
    thread_id = f"eval-{case['id']}"
    for earlier in case.get("history", []):
        _ask(engine, case, earlier, thread_id)
    started = time.perf_counter()
    values = _ask(engine, case, case["question"], thread_id)
    latency_ms = round((time.perf_counter() - started) * 1000, 1)

    telemetry = values.get("telemetry", {})
    answer = values.get("generation", "")
    documents = values.get("documents", [])
    expect = case.get("expect", "answer")
    abstained = bool(telemetry.get("abstained"))
    result = {
        "id": case["id"], "split": case.get("split", "test"), "suite": case.get("suite", "en"),
        "workspace": case["workspace"], "expect": expect, "question": case["question"], "answer": answer,
        "documents": documents, "citations": values.get("citations", []), "latency_ms": latency_ms,
        "abstained": abstained, "held": values["_held"], "degraded": values.get("degraded", []),
        "best_rerank_score": telemetry.get("best_rerank_score"),
    }
    if expect == "denied":
        result["passed"] = "ACCESS DENIED" in answer
    elif expect == "abstain":
        result["passed"] = abstained
    elif expect == "chitchat":
        result["passed"] = values.get("intent") == "chitchat"
    else:
        keywords = case.get("expected_keywords", [])
        result["context_recall"] = keyword_recall(" ".join(documents), keywords)
        result["answer_recall"] = keyword_recall(answer, keywords)
        result["passed"] = result["context_recall"] in (None, 1.0)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline retrieval, abstention and access evaluation.")
    parser.add_argument("--llm", action="store_true", help="Answer with the local Ollama model (needs 'ollama serve')")
    parser.add_argument("--external", action="store_true",
                        help="Run the public XQuAD slice in eval/external/ instead of golden.json (reported, not gated)")
    parser.add_argument("--unanswerable", action="store_true",
                        help="With the external slice: its unanswerable questions; implies --external")
    parser.add_argument("--suite", action="append", choices=sorted(SUITE_GATES), help="Run only these suites")
    args = parser.parse_args()

    external = args.external or args.unanswerable
    out_dir = OUT_DIR / "external-unanswerable" if args.unanswerable else OUT_DIR / "external" if external else OUT_DIR
    redirect_stores(out_dir)
    from langgraph.checkpoint.memory import MemorySaver

    from rag_lab.config import settings
    from rag_lab.pipeline import quotes
    from rag_lab.pipeline.graph import workflow
    from rag_lab.pipeline.ollama import ollama_models

    if args.llm:
        if settings.chat_model not in (ollama_models(timeout_sec=2) or set()):
            print(f"--llm needs {settings.chat_model}: start Ollama with 'ollama serve' and run 'make ollama-pull'.")
            return 2
    else:
        quotes._chat = stand_in_selector

    seed_policy()
    build_indices(EXTERNAL_DIR / "corpus" if external else CORPUS_DIR)
    case_file = (EXTERNAL_DIR / ("unanswerable.json" if args.unanswerable else "cases.json")) if external else GOLDEN_PATH
    cases = json.loads(case_file.read_text(encoding="utf-8"))
    if args.suite:
        cases = [c for c in cases if c.get("suite", "en") in args.suite]

    engine = workflow.compile(checkpointer=MemorySaver())
    results = [run_case(engine, case) for case in cases]

    report: dict = {"mode": "llm" if args.llm else "stand-in", "suites": {}, "results": results}
    failures: list[str] = []
    for suite in ["external"] if external else [s for s in SUITE_GATES if any(r["suite"] == s for r in results)]:
        rows = [r for r in results if r["suite"] == suite]
        test = [r for r in rows if r["split"] == "test"]
        summary = summarize(test or rows)
        gates = None if external else SUITE_GATES[suite]
        found = check_thresholds(summary, gates) if gates else []
        failures += [f"[{suite}] {f}" for f in found]
        report["suites"][suite] = {"test": summary, "thresholds": gates, "failures": found}
        print(f"\nSUITE {suite.upper()} ({'gated' if gates else 'reported, not gated'}): {json.dumps(summary)}")
        for r in test:
            if not r["passed"]:
                print(f"  not passed: {r['id']} ({r['expect']})")

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if failures:
        print("\nFAILED thresholds:\n  - " + "\n  - ".join(failures))
        return 1
    print(f"\nAll gated suites met their thresholds. Report: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
