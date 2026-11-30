"""A procedure split over several passages reaches the model whole: half of the steps is a wrong answer.

The pieces stay separate passages, in document order, so each keeps its own citation, page and conflict notes.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from rag_lab.retrieval.citation import source_label
from rag_lab.storage.vector_store import Hit, get_vector_store

# Beyond this the rest of a list is not added, and the answer waits for a person.
MAX_LIST_CHARS = 6000
_ITEM = re.compile(r"^\s*(?:[-*+\u2022]|\d{1,3}[.)])\s+")
_PIECE_ID = re.compile(r"_(\d+)_(\d+)_[0-9a-f]+$")


def _parts(text: str) -> tuple[list[str], list[str]]:
    """The heading lines every piece of a section repeats, and the piece's own lines."""
    lines = text.splitlines()
    end = 0
    while end < len(lines) and lines[end].startswith("#"):
        end += 1
    return lines[:end], lines[end:]


def _runs_on(earlier: str, later: str) -> bool:
    """True when `later` carries on a list that `earlier` was in the middle of."""
    (first_header, first), (second_header, second) = _parts(earlier), _parts(later)
    return first_header == second_header and bool(second) and bool(_ITEM.match(second[0])) and any(map(_ITEM.match, first))


def _list_around(hit: Hit, pieces: dict[int, Hit]) -> tuple[list[int], bool]:
    """The positions of the list `hit` belongs to, and whether a piece of it is missing from the index."""
    here = int(_PIECE_ID.search(hit.id).group(2))  # type: ignore[union-attr]
    first = last = here
    while first - 1 in pieces and _runs_on(pieces[first - 1].document, pieces[first].document):
        first -= 1
    while last + 1 in pieces and _runs_on(pieces[last].document, pieces[last + 1].document):
        last += 1
    first_body = _parts(pieces[first].document)[1]
    last_body = _parts(pieces[last].document)[1]
    # A list that starts at an item although an earlier number was never indexed, or has a gap
    # immediately after it while later chunks of the same section exist: that passage was withheld.
    missing_before = first > 0 and first - 1 not in pieces and bool(first_body) and bool(_ITEM.match(first_body[0]))
    missing_after = last + 1 not in pieces and any(i > last for i in pieces) and any(map(_ITEM.match, last_body))
    return list(range(first, last + 1)), missing_before or missing_after


def whole_lists(workspace: str, passages: list[dict[str, Any]], allowed: Sequence[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """The passages with every list they cut completed, and notes for the lists that could not be."""
    store = get_vector_store()
    files: dict[tuple[str, str], dict[int, Hit]] = {}
    sources = {key: str(meta.get("source", ""))
               for key, meta in store.metadata_of(workspace, [p["id"] for p in passages]).items()}
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    notes: list[str] = []
    for passage in passages:
        if passage["id"] in seen:
            continue
        source = sources.get(passage["id"], "")
        found = _PIECE_ID.search(passage["id"])
        group: list[dict[str, Any]] = [passage]
        if source and found:
            key = (source, found.group(1))
            if key not in files:
                files[key] = {int(m.group(2)): hit for hit in store.source_chunks(workspace, source, allowed)
                              if (m := _PIECE_ID.search(hit.id)) and m.group(1) == found.group(1)}
            pieces = files[key]
            here = pieces.get(int(found.group(2)))
            if here:
                positions, missing = _list_around(here, pieces)
                if missing:
                    notes.append(f"context_incomplete: part of a list in {source} is not indexed")
                if len(positions) > 1:
                    if sum(len(pieces[i].document) for i in positions) > MAX_LIST_CHARS:
                        notes.append(f"context_incomplete: a list in {source} is too long to read whole")
                    else:
                        group = [{"id": hit.id, "content": hit.document,
                                  "citation": f"[{hit.id}] {source_label(source, hit.metadata.get('page'))}"}
                                 for hit in (pieces[i] for i in positions)]
        result += [g for g in group if g["id"] not in seen]
        seen.update(g["id"] for g in group)
    return result, list(dict.fromkeys(notes))
