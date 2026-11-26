#!/usr/bin/env python3
"""Baseline: run eval/business/cases.json through the pre-redesign pipeline (tag lab-v1) with the local model.

    PYTHONPATH=. venv/bin/python eval/business/run_lab_v1.py run.json

Run it from a checkout of lab-v1 (`git worktree add <dir> lab-v1`, then PYTHONPATH=<dir>) once the redesign
has changed rag_lab. Needs `ollama serve`. Stores go to eval/out/business/, never to the real ones.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "out" / "business"
WORKSPACE = "larkfield"


def main() -> None:
    from rag_lab.ops import eval as lab_eval

    lab_eval.redirect_stores(OUT, True)
    from langgraph.checkpoint.memory import MemorySaver

    from rag_lab.ingestion.ingest import ingest_workspace
    from rag_lab.pipeline.graph import workflow
    from rag_lab.security.access import issue_token, save_policy

    def account(uid: str, clearance: str) -> dict:
        return {"password_hash": "", "clearance": clearance, "uid": uid, "token_version": 0,
                "grants": {WORKSPACE: ["query", "auto_approve"]}}

    save_policy({"version": 3, "defaults": {"role": "none"}, "groups": {},
                 "users": {"employee": account("emp00001", "public"), "admin": account("adm00001", "secret")}})
    sync = ingest_workspace(WORKSPACE, str(HERE / "corpus"))
    if not sync.ok:
        raise SystemExit(f"ingest failed: {sync.error}")
    print(f"indexed {sync.documents} documents, {sync.chunks} chunks; warnings: {sync.warnings}", flush=True)

    engine = workflow.compile(checkpointer=MemorySaver())

    def ask(case: dict, question: str, first: bool):
        config = {"configurable": {"thread_id": case["id"]}}
        inputs = {"workspace_id": WORKSPACE, "session_id": case["id"], "question": question,
                  "principal_token": issue_token(case["user"])}
        if first:
            inputs["history"] = []
        for _ in engine.stream(inputs, config=config):
            pass
        return engine.get_state(config)

    results = []
    for case in json.loads((HERE / "cases.json").read_text(encoding="utf-8")):
        if "history" in case:
            ask(case, case["history"], True)
        start = time.perf_counter()
        state = ask(case, case["question"], "history" not in case)
        values = state.values
        telemetry = values.get("telemetry", {})
        degraded = values.get("degraded", [])
        if any(d.startswith("generation_fallback") for d in degraded):
            raise SystemExit("the chat model was unavailable: this would not be a baseline")
        results.append({
            "id": case["id"],
            "answer": values.get("generation", ""),
            "context": values.get("documents", []),
            "outcome": "held" if state.next else "released",
            "not_found": bool(telemetry.get("abstained")),
            "seconds": round(time.perf_counter() - start, 1),
        })
        print(case["id"], results[-1]["outcome"], results[-1]["seconds"], flush=True)
        Path(sys.argv[1]).write_text(json.dumps({"label": "lab-v1", "results": results}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
