"""Pure scoring functions for the offline evaluation. Importing this module loads no settings."""
from __future__ import annotations

from statistics import median


def keyword_recall(text: str, keywords: list) -> float | None:
    """Share of expected facts present. A list inside the list accepts any of its alternatives."""
    if not keywords:
        return None
    folded = " ".join(text.split()).casefold()
    hits = sum(1 for k in keywords if any(a.casefold() in folded for a in ([k] if isinstance(k, str) else k)))
    return hits / len(keywords)


def mean(values: list) -> float | None:
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), 4) if present else None


def summarize(results: list[dict]) -> dict:
    answerable = [r for r in results if r["expect"] == "answer" and r.get("passed") is not None]
    latencies = [r["latency_ms"] for r in results]

    def rate(*expects: str) -> float | None:
        return mean([1.0 if r["passed"] else 0.0 for r in results if r["expect"] in expects and r["passed"] is not None])

    return {
        "cases": len(results),
        # The expected facts are in the passages handed to the answer step.
        "context_recall": mean([r.get("context_recall") for r in answerable]),
        # The expected facts are in the answer: meaningful with the real model only.
        "answer_recall": mean([r.get("answer_recall") for r in answerable]),
        "abstention_accuracy": rate("abstain"),
        "security_accuracy": rate("denied"),
        "chitchat_accuracy": rate("chitchat"),
        "held": sum(1 for r in results if r.get("held")),
        "median_latency_ms": round(median(latencies), 1) if latencies else None,
    }


def check_thresholds(summary: dict, thresholds: dict[str, float]) -> list[str]:
    failures = []
    for metric, minimum in thresholds.items():
        value = summary.get(metric)
        if value is None and metric in ("abstention_accuracy", "security_accuracy", "chitchat_accuracy"):
            continue  # a suite without such cases has nothing to gate there
        if value is None or value < minimum:
            failures.append(f"{metric} = {value} (required >= {minimum})")
    return failures
