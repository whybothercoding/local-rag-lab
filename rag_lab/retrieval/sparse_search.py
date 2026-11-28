"""Keyword (BM25) search over the index's FTS5 table (rag_lab.storage.vector_store).

Fail-closed: the clearance comes from the chunk itself, a query without an explicit clearance list sees public chunks
only, and a database error raises SparseIndexError so the caller can report the keyword search as unavailable.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
from contextlib import closing
from typing import Any

from rag_lab.retrieval.citation import source_label
from rag_lab.storage.vector_store import connect

logger = logging.getLogger("sparse_search")


class SparseIndexError(RuntimeError):
    """The keyword index cannot be searched (corruption or a database error)."""


def search_sparse_chunks(
    workspace_id: str,
    query: str,
    top_n: int = 5,
    allowed_clearances: list[str] | None = None,
) -> list[dict[str, Any]]:
    """The chunks whose words best match the query, among those the clearances allow.

    `allowed_clearances=None` means public only; an empty list returns nothing, as does an unindexed workspace.
    """
    clearances = ["public"] if allowed_clearances is None else list(allowed_clearances)
    tokens = list(dict.fromkeys(t for t in re.findall(r"[^\W_]+", query.lower()) if len(t) > 1))
    if not clearances or not tokens:
        return []
    match = " OR ".join(f'"{t}"' for t in tokens)
    marks = ", ".join("?" for _ in clearances)
    try:
        with closing(connect()) as conn:
            rows = conn.execute(
                "SELECT c.id, c.meta, c.text, c.clearance FROM chunk_words w "
                "JOIN chunks c ON c.workspace = w.workspace AND c.id = w.id "
                f"WHERE chunk_words MATCH ? AND w.workspace = ? AND c.clearance IN ({marks}) "  # noqa: S608
                "ORDER BY bm25(chunk_words) LIMIT ?",
                (match, workspace_id, *clearances, top_n),
            ).fetchall()
    except sqlite3.Error as exc:
        logger.warning("Keyword search failed on workspace %s: %s", workspace_id, exc)
        raise SparseIndexError(f"keyword index for '{workspace_id}' could not be searched: {exc}") from exc
    results = []
    for cid, meta_json, text, clearance in rows:
        meta = json.loads(meta_json)
        citation = f"[{cid}] {source_label(meta.get('source', 'document'), meta.get('page'))}"
        results.append({"id": cid, "content": text, "citation": citation, "clearance": clearance})
    return results


def indexed_clearances(workspace_id: str) -> set[str]:
    """Clearance levels present among a workspace's indexed chunks; empty when it is not indexed."""
    with closing(connect()) as conn:
        rows = conn.execute("SELECT DISTINCT clearance FROM chunks WHERE workspace = ?", (workspace_id,)).fetchall()
    return {row[0] for row in rows if row[0]}
