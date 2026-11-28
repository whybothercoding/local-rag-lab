#!/usr/bin/env python3
"""Several people asking at once: the business questions through one engine, as the running app serves them.

    PYTHONPATH=. venv/bin/python eval/load_test.py 1 3 5

One process, one thread per person, one compiled graph and one encrypted checkpoint database (Streamlit's model), with
the local chat model. Needs `ollama serve`. Stores go to eval/out/load/, never to the real ones. For each level the
answers are written in the format `eval/business/score.py` reads.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "load"
WORKSPACE = "larkfield"


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(share * len(ordered)))]


def main() -> int:
    from rag_lab.ops import eval as lab_eval

    lab_eval.redirect_stores(OUT)
    from rag_lab.ingestion.ingest import ingest_workspace
    from rag_lab.pipeline.graph import workflow
    from rag_lab.pipeline.state import SERVICE_UNAVAILABLE_MESSAGE
    from rag_lab.security.access import issue_token, save_policy
    from rag_lab.storage.checkpointer import close_checkpointer, open_checkpointer

    save_policy({"users": {name: {"password_hash": "", "role": name, "uid": uid, "token_version": 0}
                           for name, uid in (("employee", "emp00001"), ("admin", "adm00001"))}})
    corpus = HERE / "business" / "corpus"
    if not ingest_workspace(WORKSPACE, str(corpus)).ok:
        raise SystemExit("ingest failed")
    cases = json.loads((HERE / "business" / "cases.json").read_text(encoding="utf-8"))
    saver = open_checkpointer(f"sqlite:///{OUT / 'checkpoints.db'}")
    engine = workflow.compile(checkpointer=saver)

    def ask(thread: str, user: str, question: str) -> tuple[object, float]:
        config = {"configurable": {"thread_id": thread}}
        inputs = {"workspace_id": WORKSPACE, "session_id": thread, "question": question, "principal_token": issue_token(user)}
        start = time.perf_counter()
        for _ in engine.stream(inputs, config=config):
            pass
        return engine.get_state(config), time.perf_counter() - start

    def person(level: int, case: dict) -> dict:
        thread = f"{level}-{case['id']}"
        try:
            if "history" in case:
                ask(thread, case["user"], case["history"])
            state, seconds = ask(thread, case["user"], case["question"])
        except Exception as exc:  # recorded, so that a failure under load is counted, not fatal
            return {"id": case["id"], "answer": "", "context": [], "outcome": "released", "not_found": True,
                    "seconds": 0.0, "error": f"{type(exc).__name__}: {exc}"}
        values = state.values
        answer = values.get("generation", "")
        return {"id": case["id"], "answer": answer, "context": values.get("documents", []),
                "outcome": "held" if state.next else "released",
                "not_found": bool(values.get("telemetry", {}).get("abstained")), "seconds": round(seconds, 1),
                "error": "model unavailable" if answer == SERVICE_UNAVAILABLE_MESSAGE else ""}

    ask("warm-up", "employee", "When is the shop open?")  # models loaded before anything is timed
    levels = [int(a) for a in sys.argv[1:]] or [1, 3, 5]
    first: dict[str, str] = {}
    failed = False
    for level in levels:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as people:
            results = list(people.map(lambda case: person(level, case), cases))
        total = time.perf_counter() - start
        (OUT / f"level-{level}.json").write_text(json.dumps({"label": f"load-{level}", "results": results}, indent=1),
                                                 encoding="utf-8")
        errors = [f"{r['id']}: {r['error']}" for r in results if r["error"]]
        answers = {r["id"]: r["answer"] for r in results}
        first = first or answers
        seconds = [r["seconds"] for r in results if not r["error"]]
        failed = failed or bool(errors)
        print(f"{level} at once: median {statistics.median(seconds):.1f} s, 95th {percentile(seconds, 0.95):.1f} s, "
              f"slowest {max(seconds):.1f} s, {len(cases)} questions in {total:.0f} s, {len(errors)} error(s), "
              f"{sum(answers[i] != first[i] for i in answers)} answer(s) differ from the first level", flush=True)
        for line in errors:
            print("  ", line)
    close_checkpointer(saver)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
