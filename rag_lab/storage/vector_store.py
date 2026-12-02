"""The index: one SQLite file holding every workspace's chunk text, vectors, keyword index, clearance and manifest.

Three rules:

* **One write.** `publish()` replaces a workspace's chunks, keywords and manifest in a single transaction. Readers see
  the old index or the new one, and a failure leaves the old one serving: there is no second store to fall out of step.
* **Clearance is stored once**, on the chunk. The keyword search joins to it, so the two searches cannot disagree.
* **The clearance guard stays.** `query()` applies `guard_hits()` after the SQL filter: a chunk with no valid clearance,
  one the caller may not read, or another workspace's is dropped.

Search over vectors is exact (a matrix product), which at tens of thousands of chunks takes milliseconds. Similarity is
cosine similarity; the relevance gates are calibrated on that scale. Chunk text is stored in the clear.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rag_lab.config import settings
from rag_lab.retrieval.embedding_provider import FINGERPRINT_KEY

logger = logging.getLogger("vector_store")

# English stemming; folds case and accents.
TOKENIZER = "porter unicode61 remove_diacritics 2"

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS workspaces (workspace TEXT PRIMARY KEY, version INTEGER NOT NULL, fingerprint TEXT, manifest TEXT);
CREATE TABLE IF NOT EXISTS chunks (
    workspace TEXT NOT NULL, id TEXT NOT NULL, clearance TEXT NOT NULL, text TEXT NOT NULL, meta TEXT NOT NULL,
    vector BLOB NOT NULL, PRIMARY KEY (workspace, id));
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_words USING fts5(workspace UNINDEXED, id UNINDEXED, content, tokenize='{TOKENIZER}');
"""


class VectorStoreError(RuntimeError):
    """The index returned something unusable. The message says how to fix it."""


class WorkspaceNotIndexed(LookupError):
    """There is no index for this workspace."""


@dataclass(frozen=True)
class Hit:
    id: str
    document: str
    metadata: dict[str, Any]
    similarity: float


def guard_hits(hits: Sequence[Hit], workspace: str, allowed_clearances: Sequence[str]) -> list[Hit]:
    """Fail-closed check applied to every hit after the SQL filter.

    A chunk with no clearance tag is treated as unreadable, never as public.
    """
    allowed = {c.strip().lower() for c in allowed_clearances}
    kept: list[Hit] = []
    for hit in hits:
        meta = hit.metadata or {}
        clearance = str(meta.get("clearance", "")).strip().lower()
        if not clearance or clearance not in allowed:
            continue
        if meta.get("workspace", workspace) != workspace:
            continue
        kept.append(hit)
    return kept


def connect() -> sqlite3.Connection:
    """A connection to the index, creating the file (owner-only) and its tables when missing."""
    path = Path(settings.index_path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    conn = sqlite3.connect(path, timeout=30)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
    except BaseException:
        conn.close()
        raise
    return conn


# One workspace's vectors for one set of clearances, reused until the next publish.
_MATRICES: dict[tuple, tuple[list[tuple[str, str, str]], np.ndarray]] = {}
_MATRICES_LOCK = threading.Lock()


class VectorStore:
    def describe(self) -> str:
        """Where the index is, for status output."""
        return f"SQLite index at {settings.index_path}"

    def workspaces(self) -> set[str]:
        with closing(connect()) as conn:
            return {row[0] for row in conn.execute("SELECT workspace FROM workspaces")}

    def _row(self, conn: sqlite3.Connection, workspace: str) -> tuple[int, str | None, str | None]:
        row = conn.execute("SELECT version, fingerprint, manifest FROM workspaces WHERE workspace = ?",
                           (workspace,)).fetchone()
        if row is None:
            raise WorkspaceNotIndexed(workspace)
        return int(row[0]), row[1], row[2]

    def exists(self, workspace: str) -> bool:
        with closing(connect()) as conn:
            return conn.execute("SELECT 1 FROM workspaces WHERE workspace = ?", (workspace,)).fetchone() is not None

    def count(self, workspace: str) -> int:
        with closing(connect()) as conn:
            self._row(conn, workspace)
            return int(conn.execute("SELECT COUNT(*) FROM chunks WHERE workspace = ?", (workspace,)).fetchone()[0])

    def collection_metadata(self, workspace: str) -> dict[str, Any] | None:
        """What the index records about itself: the embedding model, when known."""
        with closing(connect()) as conn:
            fingerprint = self._row(conn, workspace)[1]
        return {FINGERPRINT_KEY: fingerprint} if fingerprint else {}

    def manifest(self, workspace: str) -> dict[str, Any] | None:
        """What the last publish recorded about its sources and settings, or None."""
        with closing(connect()) as conn:
            row = conn.execute("SELECT manifest FROM workspaces WHERE workspace = ?", (workspace,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def metadata_of(self, workspace: str, ids: list[str]) -> dict[str, dict[str, Any]]:
        """The stored metadata of these chunks."""
        if not ids:
            return {}
        marks = ", ".join("?" for _ in ids)
        with closing(connect()) as conn:
            rows = conn.execute(f"SELECT id, meta FROM chunks WHERE workspace = ? AND id IN ({marks})",  # noqa: S608  # nosec B608
                                (workspace, *ids)).fetchall()
        return {row[0]: json.loads(row[1]) for row in rows}

    def source_chunks(self, workspace: str, source: str, allowed_clearances: Sequence[str]) -> list[Hit]:
        """Every chunk of one file the caller may read, in no particular order."""
        with closing(connect()) as conn:
            rows = conn.execute("SELECT id, text, meta, clearance FROM chunks WHERE workspace = ? "
                                "AND json_extract(meta, '$.source') = ?", (workspace, source)).fetchall()
        hits = [Hit(cid, text, {**json.loads(meta), "workspace": workspace, "clearance": clearance}, 0.0)
                for cid, text, meta, clearance in rows]
        return guard_hits(hits, workspace, allowed_clearances)

    def read_vectors(self, workspace: str) -> Iterator[tuple[str, list[float]]]:
        """(chunk text, vector) for every chunk, so an unchanged chunk need not be embedded again."""
        with closing(connect()) as conn:
            self._row(conn, workspace)
            rows = conn.execute("SELECT text, vector FROM chunks WHERE workspace = ?", (workspace,)).fetchall()
        for text, blob in rows:
            yield text, [float(x) for x in np.frombuffer(blob, dtype=np.float32)]

    def publish(
        self,
        workspace: str,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        vectors: list[list[float]],
        fingerprint: str,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        """Replace the workspace's index with these chunks in one transaction."""
        if not len(ids) == len(documents) == len(metadatas) == len(vectors):
            # zip() would silently drop the tail: those chunks would never be found.
            raise ValueError(f"chunk lists differ in length ({len(ids)}, {len(documents)}, {len(metadatas)}, {len(vectors)})")
        if len({len(vector) for vector in vectors}) > 1:
            raise ValueError("vectors differ in length: every later search would fail")
        rows = [
            (workspace, cid, str(meta.get("clearance", "")).strip().lower(), text, json.dumps(meta),
             np.asarray(vector, dtype=np.float32).tobytes())
            for cid, text, meta, vector in zip(ids, documents, metadatas, vectors)
        ]
        with closing(connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            previous = conn.execute("SELECT version FROM workspaces WHERE workspace = ?", (workspace,)).fetchone()
            conn.execute("DELETE FROM chunks WHERE workspace = ?", (workspace,))
            conn.execute("DELETE FROM chunk_words WHERE workspace = ?", (workspace,))
            conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)", rows)
            conn.executemany("INSERT INTO chunk_words (workspace, id, content) VALUES (?, ?, ?)",
                             [(workspace, cid, text) for cid, text in zip(ids, documents)])
            version = max((previous[0] if previous else 0) + 1, time.time_ns())
            conn.execute("INSERT OR REPLACE INTO workspaces VALUES (?, ?, ?, ?)",
                         (workspace, version, fingerprint,
                          json.dumps(manifest) if manifest is not None else None))

    def delete(self, workspace: str) -> None:
        with closing(connect()) as conn, conn:
            for table in ("chunks", "chunk_words", "workspaces"):
                conn.execute(f"DELETE FROM {table} WHERE workspace = ?", (workspace,))  # noqa: S608  # nosec B608 - fixed names
        with _MATRICES_LOCK:
            for stale in [k for k in _MATRICES if k[0] == str(settings.index_path) and k[2] == workspace]:
                del _MATRICES[stale]

    def _matrix(self, workspace: str, allowed: tuple[str, ...]) -> tuple[list[tuple[str, str, str]], np.ndarray]:
        with closing(connect()) as conn:
            conn.execute("BEGIN")  # the version and the rows come from one snapshot
            version = self._row(conn, workspace)[0]
            key = (str(settings.index_path), os.stat(settings.index_path).st_ino, workspace, version, allowed)
            with _MATRICES_LOCK:
                cached = _MATRICES.get(key)
            if cached is not None:
                return cached
            marks = ", ".join("?" for _ in allowed)
            rows = conn.execute(
                f"SELECT id, text, meta, vector FROM chunks WHERE workspace = ? AND clearance IN ({marks})",  # noqa: S608  # nosec B608
                (workspace, *allowed)).fetchall() if allowed else []
        found = [(row[0], row[1], row[2]) for row in rows]
        if rows:
            matrix = np.stack([np.frombuffer(row[3], dtype=np.float32) for row in rows]).astype(np.float64)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.where(norms == 0.0, 1.0, norms)
        else:
            matrix = np.zeros((0, 0))
        with _MATRICES_LOCK:
            for stale in [k for k in _MATRICES if k[:3] == key[:3] and k[3] != version]:
                del _MATRICES[stale]
            _MATRICES[key] = (found, matrix)
        return found, matrix

    def _search(self, workspace: str, vector: list[float], n: int, allowed_clearances: Sequence[str]) -> list[Hit]:
        found, matrix = self._matrix(workspace, tuple(sorted({c.strip().lower() for c in allowed_clearances})))
        if not found:
            return []
        query = np.asarray(vector, dtype=np.float64)
        if query.shape[0] != matrix.shape[1]:
            raise VectorStoreError(f"the index of '{workspace}' holds {matrix.shape[1]}-number vectors, the question has "
                                   f"{query.shape[0]}: re-index with 'make sync FORCE=1'")
        scores = matrix @ (query / (np.linalg.norm(query) or 1.0))
        best = np.argsort(-scores, kind="stable")[:n]
        return [Hit(id=found[i][0], document=found[i][1], metadata=json.loads(found[i][2]), similarity=float(scores[i]))
                for i in best]

    def query(self, workspace: str, vector: list[float], n: int, allowed_clearances: Sequence[str]) -> list[Hit]:
        """Nearest chunks the caller may read. Raises WorkspaceNotIndexed when the workspace has no index."""
        return guard_hits(self._search(workspace, vector, n, allowed_clearances), workspace, allowed_clearances)


def get_vector_store() -> VectorStore:
    return VectorStore()


def vector_store_status() -> tuple[bool, str]:
    """(healthy, one line) for `make status`: where the index is, and whether it answers."""
    store = get_vector_store()
    try:
        return True, f"{store.describe()}: {len(store.workspaces())} workspace(s)"
    except Exception as exc:
        return False, f"{store.describe()} is unreadable ({type(exc).__name__}): search is unavailable"
