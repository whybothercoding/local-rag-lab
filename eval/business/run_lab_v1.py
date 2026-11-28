#!/usr/bin/env python3
"""Baseline: run eval/business/cases.json through the pre-redesign pipeline (tag lab-v1) with the local model.

    PYTHONPATH=. venv/bin/python eval/business/run_lab_v1.py run.json

Run it from a checkout of lab-v1 (`git worktree add <dir> lab-v1`, then PYTHONPATH=<dir>) once the redesign
has changed rag_lab. A second argument labels a run of changed code instead, while it still has the lab-v1 pipeline. Needs `ollama serve`. Stores go to eval/out/business/, never to the real ones.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "out" / "business"
WORKSPACE = "larkfield"


def provenance(label: str) -> dict:
    """What was measured, so a later run is only compared like for like (Ollama.app updates itself)."""
    def out(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=HERE).stdout.strip()

    import rag_lab
    from rag_lab.config import settings

    root = Path(rag_lab.__file__).resolve().parents[1]
    if label == "lab-v1" and subprocess.run(["git", "-C", str(root), "diff", "--quiet", "lab-v1", "--", "rag_lab"]).returncode:
        raise SystemExit(f"rag_lab under {root} differs from lab-v1: this would not be the baseline")
    name = settings.chat_model
    model = next(line.split()[1] for line in out("ollama", "list").splitlines()
                 if line.split()[:1] in ([name], [f"{name}:latest"]))
    return {"lab_v1": out("git", "rev-parse", "lab-v1^{commit}"), "head": out("git", "rev-parse", "HEAD"), "ollama": out("ollama", "--version"),
            "model": f"{name} {model}"}


def main() -> None:
    from rag_lab.ops import eval as lab_eval

    import inspect

    # The baseline's runner took a second argument; the current one does not.
    lab_eval.redirect_stores(*([OUT, True][: len(inspect.signature(lab_eval.redirect_stores).parameters)]))
    label = sys.argv[2] if len(sys.argv) > 2 else "lab-v1"
    measured = provenance(label)
    from langgraph.checkpoint.memory import MemorySaver

    from rag_lab.ingestion.ingest import ingest_workspace
    from rag_lab.pipeline.graph import workflow
    from rag_lab.security.access import issue_token, save_policy

    if label == "lab-v1":
        def account(uid: str, clearance: str) -> dict:
            return {"password_hash": "", "clearance": clearance, "uid": uid, "token_version": 0,
                    "grants": {WORKSPACE: ["query", "auto_approve"]}}

        save_policy({"version": 3, "defaults": {"role": "none"}, "groups": {},
                     "users": {"employee": account("emp00001", "public"), "admin": account("adm00001", "secret")}})
    else:  # two roles: what an account reads follows its role
        save_policy({"users": {name: {"password_hash": "", "role": name, "uid": uid, "token_version": 0}
                               for name, uid in (("employee", "emp00001"), ("admin", "adm00001"))}})
    corpus = HERE / "corpus"
    if label == "lab-v1":  # lab-v1 read access from `.clearance` markers, not from folder names
        corpus = Path(shutil.copytree(corpus, OUT / "corpus", dirs_exist_ok=True))
        (corpus / "admins" / ".clearance").write_text("secret\n", encoding="utf-8")
    sync = ingest_workspace(WORKSPACE, str(corpus))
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
        if any(d.startswith(("generation_fallback", "answer_unavailable")) for d in degraded):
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
        Path(sys.argv[1]).write_text(json.dumps({"label": label, "provenance": measured, "results": results}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
