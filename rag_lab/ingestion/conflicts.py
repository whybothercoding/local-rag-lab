"""Find documents that look like versions of each other and state different figures.

The rule is narrow on purpose, so that it is predictable and never needs a model: two files whose name, headings and
sentence are the same once the numbers are masked (in the file name only a year: room_1 and room_2 are two things),
but whose sentences differ ("Holiday policy 2024 ... 22 days" and
"Holiday policy 2026 ... 25 days"). Only files of the same clearance are compared, so a warning can never name a
document its reader may not see. A rewritten policy that words a rule differently is not detected: keeping one current
copy of each document remains the real safeguard.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag_lab.pipeline.quotes import units

_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
_YEAR = re.compile(r"\d{4}")


def _masked(text: str, number: re.Pattern[str] = _NUMBER) -> str:
    return number.sub("#", " ".join(re.split(r"[_\-\s]+", text.casefold())))


def find_conflicts(chunks: list[str], metadatas: list[dict[str, Any]]) -> list[tuple[int, str, str]]:
    """(chunk position, the sentence in it, the other file that states it differently), for every such sentence."""
    seen: dict[tuple, list[tuple[int, str, str]]] = defaultdict(list)
    for position, (chunk, meta) in enumerate(zip(chunks, metadatas)):
        headings, lines = units(chunk)
        source = str(meta.get("source", ""))
        for line in lines:
            if not _NUMBER.search(line):
                continue
            key = (meta.get("clearance"), _masked(Path(source).stem, _YEAR), tuple(_masked(h) for h in headings), _masked(line))
            seen[key].append((position, line, source))
    found: list[tuple[int, str, str]] = []
    for group in seen.values():
        for position, line, source in group:
            other = next((s for _, text, s in group if s != source and text != line), None)
            if other is not None:
                found.append((position, line, other))
    return found
