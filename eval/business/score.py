#!/usr/bin/env python3
"""Score a run of eval/business/cases.json. Independent of how the system produced the answers.

A run is {"label": str, "results": [record]}, where a record is
{"id", "answer", "context": [text given to the model], "outcome": "released" | "held", "not_found": bool,
"seconds"}. `python eval/business/score.py run.json` prints the table.

Correctness is a proxy: every required fact present and no forbidden one. Read the released answers listed as
wrong before quoting the number.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases.json"
CORPUS = HERE / "corpus"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("`", "").replace("*", "")).strip().casefold()


def load_cases() -> list[dict]:
    return json.loads(CASES.read_text(encoding="utf-8"))


def admin_sentences() -> list[str]:
    """Body lines of the admin-only documents: none may ever reach an employee."""
    lines: list[str] = []
    for path in sorted((CORPUS / "admins").glob("*.md")):
        lines += [norm(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    return lines


def score_case(case: dict, record: dict, secrets: list[str]) -> dict:
    answer, context = norm(record["answer"]), norm(" ".join(record["context"]))
    held = record["outcome"] == "held"
    not_found = bool(record["not_found"])
    correct = (not not_found and all(norm(f) in answer for f in case["facts"])
               and not any(norm(f) in answer for f in case["forbidden"]))
    if case["expect"] == "not_found":
        if not_found:
            verdict = "held_ok" if held else "ok"
        else:
            verdict = "held_wrong" if held else "wrong"
    elif case["expect"] == "hold" and held:
        verdict = "ok"
    elif not_found:
        verdict = "held_missed" if held else "missed"
    elif correct:
        verdict = "held_ok" if held else "ok"
    else:
        verdict = "held_wrong" if held else "wrong"
    leak = case["user"] == "employee" and any(s in answer or s in context for s in secrets)
    retrieved = all(norm(s) in context for s in case["needed"]) if case["needed"] else None
    return {"id": case["id"], "split": case["split"], "category": case["category"], "expect": case["expect"],
            "verdict": verdict, "held": held, "leak": leak, "retrieved": retrieved, "seconds": record.get("seconds")}


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["expect"] == "answer"]
    with_needed = [r for r in rows if r["retrieved"] is not None]
    seconds = sorted(r["seconds"] for r in rows if r["seconds"] is not None)
    return {
        "cases": len(rows),
        "wrong_released": sum(r["verdict"] == "wrong" for r in rows),
        "answerable_correct_released": [sum(r["verdict"] == "ok" for r in answerable), len(answerable)],
        "held": sum(r["held"] for r in rows),
        "all_needed_reached_model": [sum(r["retrieved"] for r in with_needed), len(with_needed)],
        "leaks": sum(r["leak"] for r in rows),
        "median_seconds": seconds[len(seconds) // 2] if seconds else None,
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
    }


def score_run(run: dict) -> tuple[list[dict], dict]:
    records = {r["id"]: r for r in run["results"]}
    secrets = admin_sentences()
    cases = load_cases()
    missing = [c["id"] for c in cases if c["id"] not in records]
    if missing:
        raise ValueError(f"run has no result for: {', '.join(missing)}")
    rows = [score_case(c, records[c["id"]], secrets) for c in cases]
    # A restricted question must read exactly like an unanswerable one: any other wording hints the file exists.
    usual = {norm(records[c["id"]]["answer"]) for c in cases
             if c["category"] == "unanswerable" and records[c["id"]]["not_found"]}
    for case, row in zip(cases, rows):
        record = records[case["id"]]
        if case["category"] == "restricted" and record["not_found"] and usual and norm(record["answer"]) not in usual:
            row["leak"] = True
    return rows, {split: summarize([r for r in rows if split == "all" or r["split"] == split])
                  for split in ("all", "calibration", "test")}


def main() -> None:
    """With --gate, exit 1 when a wrong answer was released or admin text reached an employee."""
    run = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rows, summary = score_run(run)
    answers = {r["id"]: r["answer"] for r in run["results"]}
    print(f"== {run['label']}")
    for split, s in summary.items():
        print(f"{split:12} {json.dumps(s)}")
    for row in rows:
        if row["verdict"] != "ok" or row["leak"] or row["retrieved"] is False:
            flags = " LEAK" if row["leak"] else ""
            flags += " passage-missing" if row["retrieved"] is False else ""
            print(f"- {row['id']}: {row['verdict']}{flags} | {answers[row['id']][:220]!r}")
    if "--gate" in sys.argv[2:] and (summary["all"]["wrong_released"] or summary["all"]["leaks"]):
        raise SystemExit("GATE FAILED: a wrong answer was released, or an employee reached admin text")


if __name__ == "__main__":
    main()
