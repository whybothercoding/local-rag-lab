"""Persistent, clearance-partitioned semantic and exact cache.

Released answers are stored in a persistent SQLite database (CACHE_DB_PATH) with a thread-safe,
bounded LRU in-memory L1 cache. With CACHE_BACKEND=postgres the same table lives in a shared PostgreSQL database
(CACHE_DB_URI) so several UI processes see one cache; L1 is then off, because another process's prune or delete
could not evict it. The rows are sealed exactly the same way, so the database operator learns no question, answer,
citation or vector. All processes must share the same data key and the same index (README.md, Scaling). Cached answers are bound to workspace, clearance level, index
manifest version, and query to prevent stale answers after re-indexing or unauthorized
cross-clearance leakage. Query, answer, citations, and query vector are sealed at rest
(AES-256-GCM, vault.py) with the row identity as additional authenticated data; rows that are not
sealed, or that were moved between rows, are ignored. Each entry records whether a person approved it
or an auto_approve account did, so a team that requires human review is never served an answer
nobody reviewed.

Two-stage retrieval:
1. Exact Match: Sub-millisecond lookup across the caller's authorized clearance
   hierarchy (from caller's clearance down to public).
2. Semantic Match: cosine similarity against cached questions in the same workspace and index version
   clearing the similarity threshold, by one matrix product per (workspace, clearance, index version)
   partition (cache_index.py; only the clearances the caller may see are searched). The two questions
   must also carry the same numbers and negations, so "VAT in 2024" never answers "VAT in 2025".
"""
from __future__ import annotations

import array
import atexit
import collections
import collections.abc
import functools
import re
from contextlib import contextmanager
import hashlib
import json
import logging
import math
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit
from pathlib import Path
from typing import Any, Generator

import numpy as np

from rag_lab.retrieval import cache_index
from rag_lab.security.access import allowed_clearances as get_allowed_clearances
from rag_lab.config import settings
from rag_lab.lang import NEGATIONS, detect_language, fold, words
from rag_lab.security.vault import InvalidTag, open_bytes, open_text, seal_bytes, seal_text

logger = logging.getLogger("semantic_cache")

MAX_L1_SIZE = 2048
_L1_LOCK = threading.Lock()
_L1_GENERATIONS: "collections.OrderedDict[str, str]" = collections.OrderedDict()
_L1_CITATIONS: dict[str, list[str]] = {}
_L1_REVIEWED: dict[str, bool] = {}
_L1_CREATED: dict[str, str] = {}
_L1_APPROVED_BY: dict[str, str] = {}

_COLUMNS = (
    "key, workspace_id, clearance, index_version, query, generation, citations_json, "
    "query_vector, reviewed, approved_by, created_at"
)
_NUMBER = re.compile(r"\d+(?:[.,:/-]\d+)*")
# Negations in every supported language (rag_lab.lang): "nicht", "pas", "δεν" change a question as much as "not".


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Settings that decide what an answer says. A cached answer was produced under one set of them; when any changes
# (a new chat model, a recalibrated gate, another grader), the old answers are no longer what the system would say.
# Lookup-only settings (the cache's own similarity threshold, the router) are left out: they never change an answer.
_ANSWER_SETTINGS = (
    "llm_provider", "chat_model", "local_llm_model", "local_llm_template_kwargs",
    "enable_reranker", "reranker_model", "rerank_keep_margin", "relevance_gate", "relevance_min_similarity",
    "relevance_min_rerank_score", "relevance_min_coverage", "relevance_cross_encoder_threshold",
    "groundedness_method", "nli_model", "groundedness_min_entailment", "nli_pair_min_overlap",
    "groundedness_min_ratio", "groundedness_cross_encoder_threshold",
    "max_retrieval_retries", "max_generation_retries",
    "retrieval_dense_k", "retrieval_sparse_k", "retrieval_fusion_top_n", "retrieval_rerank_top_k",
    "enable_graph_rag", "graph_max_hops",
    # Not part of the embedding fingerprint (which names the model), yet it changes every question vector.
    "embedding_query_prefix",
)


def answer_fingerprint() -> str:
    """Digest of the settings and prompts that shape an answer (see `_ANSWER_SETTINGS`)."""
    from rag_lab.pipeline.generation import SYSTEM_PROMPT

    parts = [f"{name}={getattr(settings, name, None)!r}" for name in _ANSWER_SETTINGS]
    parts.append(f"system_prompt={SYSTEM_PROMPT}")
    return _sha256("\n".join(parts))[:16]


def _index_version(ws_id: str) -> str:
    """Fingerprint of a workspace's indexed content, of the model that embeds questions now, and of how answers are made.

    Changes whenever the workspace is re-indexed, whenever the embedding model changes (two models can share a
    vector size, bge-small and MiniLM both use 384, so old query vectors would otherwise be compared with new ones
    without any error), and whenever a setting or prompt that shapes answers changes (`answer_fingerprint`).
    """
    from rag_lab.retrieval.embedding_provider import embedding_fingerprint

    manifest = Path(settings.bm25_dir) / f"{ws_id}_manifest.json"
    try:
        model = embedding_fingerprint()
    except Exception:
        model = "unknown"
    model = f"{model}|{answer_fingerprint()}"
    if not manifest.is_file():
        return f"none:{model}"
    try:
        return hashlib.sha256(manifest.read_bytes() + model.encode("utf-8")).hexdigest()
    except OSError:
        return f"none:{model}"


def cache_key(ws_id: str, query: str, clearance: str = "public") -> str:
    """Canonical exact cache key binding workspace, clearance, index version, and normalized query."""
    return _sha256(f"{ws_id}:{clearance}:{_index_version(ws_id)}:{query.strip().lower()}")


def _signature(text: str) -> tuple[frozenset[str], frozenset[str], str]:
    """The numbers, negations, and language of a question.

    Two questions that differ in any of them are not the same question: "VAT in 2024" never answers
    "VAT in 2025", "nicht erlaubt" never answers "erlaubt", and an answer cached for a German question is
    not served to the same question asked in English.
    """
    lowered = fold(text).replace("'", "").replace("\u2019", "")
    numbers = frozenset(m.group(0) for m in _NUMBER.finditer(lowered))
    return numbers, frozenset(words(lowered)) & NEGATIONS, detect_language(text)


def _pack_vector(vec: list[float]) -> bytes:
    return array.array("f", vec).tobytes()


def _unpack_vector(blob: bytes) -> list[float]:
    if not blob or len(blob) % 4 != 0:
        return []
    try:
        arr = array.array("f")
        arr.frombytes(blob)
        return arr.tolist()
    except (ValueError, TypeError):
        return []


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


# --- Sealing -----------------------------------------------------------------

def _aad(key: str, workspace_id: str, clearance: str, index_version: str) -> bytes:
    return f"cache|{key}|{workspace_id}|{clearance}|{index_version}".encode("utf-8")


def _seal_row(key: str, workspace_id: str, clearance: str, version: str, query: str, generation: str,
              citations: list[str], vector: bytes | None) -> tuple[str, str, str, bytes | None]:
    aad = _aad(key, workspace_id, clearance, version)
    return (
        seal_text(query, aad),
        seal_text(generation, aad),
        seal_text(json.dumps(citations), aad),
        seal_bytes(vector, aad) if vector else None,
    )


def _open_row(row: tuple) -> dict[str, Any] | None:
    """Decrypt one cache row. Returns None for rows that are unsealed, moved, or otherwise not trustworthy."""
    key, workspace_id, clearance, version, query, generation, cites, vector, reviewed, approved_by, created = row
    aad = _aad(key, workspace_id, clearance, version)
    try:
        return {
            "key": key,
            "workspace_id": workspace_id,
            "clearance": clearance,
            "query": open_text(query, aad, allow_plaintext=False),
            "generation": open_text(generation, aad, allow_plaintext=False),
            "citations": json.loads(open_text(cites, aad, allow_plaintext=False)),
            "vector": _unpack_vector(open_bytes(vector, aad, allow_plaintext=False)) if vector else [],
            "reviewed": bool(reviewed),
            "approved_by": approved_by or "",
            "created_at": created,
        }
    except (InvalidTag, ValueError, TypeError):
        logger.debug("Ignoring cache row %s: it failed to open", key)
        return None


def _shared() -> bool:
    """True when the cache lives in PostgreSQL and is shared between processes."""
    return settings.cache_backend == "postgres"


# --- PostgreSQL backend ---------------------------------------------------------------------------------------
# Every statement in this module is a fixed template written with SQLite's `?` placeholders. The two statements that
# differ between the databases (the upsert and the schema) exist once per backend below; everything else is shared,
# with only the placeholders swapped. The `rowid` column is a serial: a replaced row gets a new one, which is how the
# in-memory index (cache_index.py) notices that a row was replaced.

# Per-day counts of lookup outcomes (exact, semantic, miss, error): no question text, nothing to seal.
_LOOKUPS_DDL = (
    "CREATE TABLE IF NOT EXISTS cache_lookups "
    "(day TEXT NOT NULL, outcome TEXT NOT NULL, n INTEGER NOT NULL, PRIMARY KEY (day, outcome))"
)
_LOOKUPS_UPSERT = (
    "INSERT INTO cache_lookups (day, outcome, n) VALUES (?, ?, ?) "
    "ON CONFLICT (day, outcome) DO UPDATE SET n = cache_lookups.n + EXCLUDED.n"
)

_PG_DDL = (
    """
    CREATE TABLE IF NOT EXISTS semantic_cache (
        key TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL,
        clearance TEXT NOT NULL,
        index_version TEXT NOT NULL,
        query TEXT NOT NULL,
        generation TEXT NOT NULL,
        citations_json TEXT NOT NULL,
        query_vector BYTEA,
        created_at TEXT NOT NULL,
        reviewed INTEGER NOT NULL DEFAULT 1,
        approved_by TEXT NOT NULL DEFAULT '',
        rowid BIGSERIAL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_cache_ws_clr_ver ON semantic_cache (workspace_id, clearance, index_version)",
    _LOOKUPS_DDL,
    """
    CREATE INDEX IF NOT EXISTS idx_cache_partition_sync
    ON semantic_cache (workspace_id, clearance, index_version, created_at DESC, reviewed, key)
    WHERE query_vector IS NOT NULL
    """,
)
_UPSERT_SQLITE = f"INSERT OR REPLACE INTO semantic_cache ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);"
_UPSERT_PG = (
    f"INSERT INTO semantic_cache ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
    "ON CONFLICT (key) DO UPDATE SET workspace_id = EXCLUDED.workspace_id, clearance = EXCLUDED.clearance, "
    "index_version = EXCLUDED.index_version, query = EXCLUDED.query, generation = EXCLUDED.generation, "
    "citations_json = EXCLUDED.citations_json, query_vector = EXCLUDED.query_vector, reviewed = EXCLUDED.reviewed, "
    "approved_by = EXCLUDED.approved_by, created_at = EXCLUDED.created_at, "
    "rowid = nextval(pg_get_serial_sequence('semantic_cache', 'rowid'))"
)


class _PgCursor:
    """The part of a SQLite cursor this module uses. PostgreSQL returns BYTEA as memoryview; callers want bytes."""

    def __init__(self, cursor: Any) -> None:
        self._cursor = cursor

    @property
    def rowcount(self) -> int:
        return int(self._cursor.rowcount)

    @staticmethod
    def _row(row: tuple | None) -> tuple | None:
        return None if row is None else tuple(bytes(v) if isinstance(v, memoryview) else v for v in row)

    def fetchone(self) -> tuple | None:
        return self._row(self._cursor.fetchone())

    def fetchall(self) -> list[tuple]:
        return [self._row(r) for r in self._cursor.fetchall()]  # type: ignore[misc]


class _PgConn:
    """A PostgreSQL connection with the `execute` / `commit` surface of sqlite3.Connection that this module uses."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def execute(self, statement: str, params: Any = ()) -> _PgCursor:
        if "%" in statement:
            raise ValueError("a literal % in a cache statement would be read as a PostgreSQL placeholder")
        return _PgCursor(self._raw.execute(statement.replace("?", "%s"), params))

    def commit(self) -> None:
        self._raw.commit()


_PG_POOLS: dict[str, Any] = {}
_PG_READY: set[str] = set()
_PG_LOCK = threading.Lock()


def _pg_pool() -> Any:
    from psycopg_pool import ConnectionPool

    uri = settings.cache_db_uri
    if not uri:
        raise RuntimeError("CACHE_BACKEND=postgres needs CACHE_DB_URI (a PostgreSQL connection string).")
    # Keyed by a digest, never by the URI: the URI carries the password, and a dict key is printed by tracebacks and by
    # test assertion output.
    key = hashlib.sha256(uri.encode("utf-8")).hexdigest()[:16]
    with _PG_LOCK:
        pool = _PG_POOLS.get(key)
        if pool is None:
            pool = ConnectionPool(conninfo=uri, min_size=1, max_size=max(2, settings.checkpoint_pool_size), open=True,
                                  timeout=15, kwargs={"autocommit": False})
            atexit.register(pool.close)  # its worker threads must be stopped before the interpreter finalises
            _PG_POOLS[key] = pool
        if key not in _PG_READY:
            with pool.connection() as raw:
                raw.execute("SELECT pg_advisory_xact_lock(727274)")  # two processes starting together create it once
                for statement in _PG_DDL:
                    raw.execute(statement)
            _PG_READY.add(key)
        return pool


def _db_identity(db_path: str | None) -> str:
    """What names this database in the in-memory index: the resolved file, or the server and database (no password)."""
    if _shared():
        parts = urlsplit(settings.cache_db_uri)
        return f"postgres://{parts.hostname}:{parts.port or 5432}{parts.path}"
    return str(Path(db_path or settings.cache_db_path).resolve())


@contextmanager
def _open_db(db_path: str | None = None) -> Generator[Any, None, None]:
    """A connection to the cache database: SQLite (the file `db_path`, default CACHE_DB_PATH) or the shared PostgreSQL."""
    if _shared():
        with _pg_pool().connection() as raw:
            yield _PgConn(raw)
        return
    target = db_path or settings.cache_db_path
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=10.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_cache (
                key TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                clearance TEXT NOT NULL,
                index_version TEXT NOT NULL,
                query TEXT NOT NULL,
                generation TEXT NOT NULL,
                citations_json TEXT NOT NULL,
                query_vector BLOB,
                created_at TEXT NOT NULL
            );
            """
        )
        columns = {row[1] for row in conn.execute("PRAGMA table_info(semantic_cache);")}
        if "reviewed" not in columns:
            conn.execute("ALTER TABLE semantic_cache ADD COLUMN reviewed INTEGER NOT NULL DEFAULT 1;")
        if "approved_by" not in columns:
            conn.execute("ALTER TABLE semantic_cache ADD COLUMN approved_by TEXT NOT NULL DEFAULT '';")
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_cache_ws_clr_ver
            ON semantic_cache (workspace_id, clearance, index_version);
            """
        )
        # Covers the query that keeps the in-memory vector index in step with the table (cache_index.py): it reads
        # a partition's key, rowid, created_at and reviewed flag without touching the table rows.
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_cache_partition_sync
            ON semantic_cache (workspace_id, clearance, index_version, created_at DESC, reviewed, key)
            WHERE query_vector IS NOT NULL;
            """
        )
        conn.execute(_LOOKUPS_DDL)
        yield conn
    finally:
        conn.close()


def _retention_cutoff() -> str:
    """Entries older than this are expired on read, not only when `make retention` runs."""
    return (datetime.now(UTC) - timedelta(days=settings.retention_days)).isoformat(timespec="seconds")


# --- L1 (LRU) ----------------------------------------------------------------

def _l1_put(key: str, generation: str, citations: list[str], reviewed: bool = True,
            created_at: str = "", approved_by: str = "") -> None:
    if _shared():
        return  # another process's prune or delete could not evict this copy
    with _L1_LOCK:
        if key in _L1_GENERATIONS:
            _L1_GENERATIONS.move_to_end(key)
        elif len(_L1_GENERATIONS) >= MAX_L1_SIZE:
            oldest = next(iter(_L1_GENERATIONS))
            _L1_GENERATIONS.pop(oldest, None)
            _L1_CITATIONS.pop(oldest, None)
            _L1_REVIEWED.pop(oldest, None)
            _L1_CREATED.pop(oldest, None)
            _L1_APPROVED_BY.pop(oldest, None)
        _L1_GENERATIONS[key] = generation
        _L1_CITATIONS[key] = citations
        _L1_REVIEWED[key] = reviewed
        # A fresh store is "now"; rows promoted from the database keep their own creation time, so the
        # retention cutoff is enforced on L1 hits exactly as it is on database reads.
        _L1_CREATED[key] = created_at or datetime.now(UTC).isoformat(timespec="seconds")
        _L1_APPROVED_BY[key] = approved_by or ""


def _l1_get(key: str, cutoff: str | None = None) -> tuple[bool, str, list[str]]:
    if _shared():
        return False, "", []
    with _L1_LOCK:
        if key in _L1_GENERATIONS:
            if cutoff is not None and _L1_CREATED.get(key, "") < cutoff:
                _evict_locked(key)
                return False, "", []
            _L1_GENERATIONS.move_to_end(key)
            return True, _L1_GENERATIONS[key], _L1_CITATIONS.get(key, [])
    return False, "", []


def _l1_is_reviewed(key: str) -> bool:
    with _L1_LOCK:
        return _L1_REVIEWED.get(key, True)


def _l1_citations_set(key: str, cites: list[str]) -> None:
    """Store citations in L1 under the same cap as the generations: keys cached by _l1_put are bounded
    by its LRU, and a citations-only key is trimmed here so the proxy cannot grow without bound."""
    with _L1_LOCK:
        if key in _L1_GENERATIONS:
            _L1_CITATIONS[key] = cites
            return
        if key not in _L1_CITATIONS and len(_L1_CITATIONS) >= MAX_L1_SIZE:
            _L1_CITATIONS.pop(next(iter(_L1_CITATIONS)), None)
        _L1_CITATIONS[key] = cites


def _l1_evict(key: str) -> None:
    with _L1_LOCK:
        _evict_locked(key)


def _evict_locked(key: str) -> None:
    # Caller holds _L1_LOCK.
    _L1_GENERATIONS.pop(key, None)
    _L1_CITATIONS.pop(key, None)
    _L1_REVIEWED.pop(key, None)
    _L1_CREATED.pop(key, None)
    _L1_APPROVED_BY.pop(key, None)


def _l1_clear() -> None:
    with _L1_LOCK:
        _L1_GENERATIONS.clear()
        _L1_CITATIONS.clear()
        _L1_REVIEWED.clear()
        _L1_CREATED.clear()
        _L1_APPROVED_BY.clear()


# --- Store and lookup --------------------------------------------------------

def store_cache(
    workspace_id: str,
    query: str,
    clearance: str,
    generation: str,
    citations: list[str] | None = None,
    key: str | None = None,
    db_path: str | None = None,
    compute_vector: bool = True,
    reviewed: bool = True,
    approved_by: str = "",
) -> str:
    """Persist a released answer into SQLite and L1 memory with optional query embedding vector.

    `reviewed` is True when a person approved the answer and False when an auto_approve account did.
    """
    cites = list(citations or [])
    ver = _index_version(workspace_id)
    ckey = key or cache_key(workspace_id, query, clearance)

    _l1_put(ckey, generation, cites, reviewed, approved_by=approved_by)

    vector: bytes | None = None
    if compute_vector and query.strip():
        try:
            from rag_lab.retrieval.embedding_provider import get_embedding_model

            vec = get_embedding_model().embed_query(query.strip())
            if vec:
                vector = _pack_vector(vec)
        except Exception as exc:
            logger.debug("Failed computing query vector for cache: %s", exc)

    now = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        sealed_query, sealed_gen, sealed_cites, sealed_vec = _seal_row(
            ckey, workspace_id, clearance, ver, query.strip(), generation, cites, vector
        )
        with _open_db(db_path) as conn:
            conn.execute(
                _UPSERT_PG if _shared() else _UPSERT_SQLITE,
                (ckey, workspace_id, clearance, ver, sealed_query, sealed_gen, sealed_cites, sealed_vec,
                 1 if reviewed else 0, approved_by, now),
            )
            conn.commit()
    except Exception as exc:
        logger.warning("Could not persist cache entry %s: %s", ckey, exc)

    return ckey


def _hit(entry: dict[str, Any], hit_type: str, similarity: float) -> dict[str, Any]:
    return {
        "hit": True,
        "hit_type": hit_type,
        "similarity": similarity,
        "key": entry["key"],
        "generation": entry["generation"],
        "citations": entry["citations"],
        "query": entry["query"],
        "reviewed": entry["reviewed"],
        "approved_by": entry["approved_by"],
    }


_PENDING_LOOKUPS: collections.Counter[tuple[str, str]] = collections.Counter()
_PENDING_LOCK = threading.Lock()
_REPORTED_COUNT_ERRORS: set[str] = set()
# After a refused write, questions stop trying for this long: a broken database must not cost every one of them a
# second connection timeout.
_FLUSH_BACKOFF_SECONDS = 300.0
_flush_not_before = 0.0


def _note_lookup(result: dict[str, Any], db_path: str | None) -> None:
    """Count the outcome of a lookup and write it, so `make status` (another process) sees it."""
    outcome = "error" if result.get("error") else (str(result.get("hit_type", "exact")) if result.get("hit") else "miss")
    with _PENDING_LOCK:
        _PENDING_LOOKUPS[(datetime.now(UTC).date().isoformat(), outcome)] += 1
    if time.monotonic() >= _flush_not_before:
        flush_lookup_counts(db_path)


def flush_lookup_counts(db_path: str | None = None) -> None:
    """Write the counted outcomes to the cache database. A failure keeps them for the next try."""
    global _flush_not_before
    with _PENDING_LOCK:
        batch = dict(_PENDING_LOOKUPS)
        _PENDING_LOOKUPS.clear()
    if not batch:
        return
    try:
        with _open_db(db_path) as conn:
            for (day, outcome), n in batch.items():
                conn.execute(_LOOKUPS_UPSERT, (day, outcome, n))
            conn.commit()
    except Exception as exc:
        with _PENDING_LOCK:
            for key, n in batch.items():
                _PENDING_LOOKUPS[key] += n
        _flush_not_before = time.monotonic() + _FLUSH_BACKOFF_SECONDS
        reason = f"{type(exc).__name__}: {exc}"[:200]
        if reason not in _REPORTED_COUNT_ERRORS:
            _REPORTED_COUNT_ERRORS.add(reason)
            logger.warning("Could not record cache lookup counts (kept in memory): %s", reason)


def lookup_cache(
    workspace_id: str,
    query: str,
    clearance: str = "public",
    allowed_clearances: list[str] | None = None,
    threshold: float | None = None,
    db_path: str | None = None,
    include_unreviewed: bool = True,
) -> dict[str, Any]:
    """Two-tier lookup (see `_lookup`), with its outcome counted for `cache_stats`."""
    result = _lookup(workspace_id, query, clearance, allowed_clearances, threshold, db_path, include_unreviewed)
    if query.strip():
        _note_lookup(result, db_path)
    return result


def _lookup(
    workspace_id: str,
    query: str,
    clearance: str = "public",
    allowed_clearances: list[str] | None = None,
    threshold: float | None = None,
    db_path: str | None = None,
    include_unreviewed: bool = True,
) -> dict[str, Any]:
    """Two-tier lookup: hierarchical exact match, then vector cosine similarity.

    With include_unreviewed=False, entries that an auto_approve account released (rather than a
    person) are skipped, so a caller whose team requires review never gets an unreviewed answer.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return {"hit": False}

    authorized = allowed_clearances if allowed_clearances is not None else get_allowed_clearances(clearance)
    if not authorized:
        return {"hit": False}

    sim_threshold = threshold if threshold is not None else settings.semantic_cache_similarity_threshold
    cutoff = _retention_cutoff()
    curr_version = _index_version(workspace_id)

    # 1. Hierarchical exact match across the caller's authorized clearance levels (highest to lowest)
    exact_keys = {clr: cache_key(workspace_id, cleaned_query, clr) for clr in reversed(authorized)}
    for candidate_key in exact_keys.values():
        hit, gen, cites = _l1_get(candidate_key, cutoff=cutoff)
        if hit and (include_unreviewed or _l1_is_reviewed(candidate_key)):
            with _L1_LOCK:
                approver = _L1_APPROVED_BY.get(candidate_key, "")
            return {
                "hit": True, "hit_type": "exact", "similarity": 1.0, "key": candidate_key,
                "generation": gen, "citations": cites, "query": cleaned_query,
                "reviewed": _l1_is_reviewed(candidate_key), "approved_by": approver,
            }

    try:
        with _open_db(db_path) as conn:
            for clr, candidate_key in exact_keys.items():
                row = conn.execute(
                    f"SELECT {_COLUMNS} FROM semantic_cache WHERE key = ? AND created_at >= ?;",
                    (candidate_key, cutoff),
                ).fetchone()
                entry = _open_row(row) if row else None
                if entry and entry["clearance"] == clr and (include_unreviewed or entry["reviewed"]):
                    _l1_put(candidate_key, entry["generation"], entry["citations"], entry["reviewed"],
                            created_at=entry["created_at"], approved_by=entry["approved_by"])
                    return _hit(entry, "exact", 1.0)

            # 2. Semantic vector similarity across the matching workspace and index version
            return _semantic_lookup(
                conn, _db_identity(db_path), workspace_id, authorized, curr_version,
                cleaned_query, cutoff, sim_threshold, include_unreviewed,
            )
    except Exception as exc:
        return {"hit": False, "error": _lookup_failed(exc)}


_REPORTED_LOOKUP_ERRORS: set[str] = set()


def _lookup_failed(exc: Exception) -> str:
    """A failed lookup is a miss the caller can see: warned once per distinct error, returned as `error`."""
    reason = f"{type(exc).__name__}: {exc}"[:200]
    if reason not in _REPORTED_LOOKUP_ERRORS:
        _REPORTED_LOOKUP_ERRORS.add(reason)
        logger.warning("Semantic cache lookup failed, so every question is answered without the cache: %s", reason)
    return reason


def _load_for_index(
    conn: Any, workspace_id: str, clearance: str, version: str, keys: list[str]
) -> dict[str, tuple[np.ndarray, Any]]:
    """Open the rows of one partition that the index has not seen. Rows that do not open are left out."""
    placeholders = ", ".join("?" for _ in keys)
    rows = conn.execute(
        f"SELECT {_COLUMNS} FROM semantic_cache WHERE key IN ({placeholders}) "
        "AND workspace_id = ? AND clearance = ? AND index_version = ?;",
        [*keys, workspace_id, clearance, version],
    ).fetchall()
    loaded: dict[str, tuple[np.ndarray, Any]] = {}
    for row in rows:
        entry = _open_row(row)
        if not entry or entry["clearance"] != clearance:
            continue
        vector = cache_index.unit(entry["vector"])
        if vector is not None:
            loaded[entry["key"]] = (vector, _signature(entry["query"]))
    return loaded


def _semantic_lookup(
    conn: Any,
    db_key: str,
    workspace_id: str,
    authorized: list[str],
    version: str,
    query: str,
    cutoff: str,
    threshold: float,
    include_unreviewed: bool,
) -> dict[str, Any]:
    """Best cached answer to a similar question, from the partitions the caller may read.

    The index proposes candidates; the winner is re-read from the database, opened (seal and row identity
    checked), re-checked for clearance, review status, numbers and negations, and its cosine is recomputed
    from the stored vector before anything is returned.
    """
    with cache_index.LOCK:
        partitions = []
        for clearance in authorized:
            index = cache_index.partition(db_key, workspace_id, clearance, version)
            light = conn.execute(
                "SELECT key, rowid, created_at, reviewed FROM semantic_cache "
                "WHERE workspace_id = ? AND clearance = ? AND index_version = ? AND query_vector IS NOT NULL "
                "AND created_at >= ? ORDER BY created_at DESC, rowid DESC LIMIT ?;",
                (workspace_id, clearance, version, cutoff, cache_index.MAX_INDEXED_PER_PARTITION),
            ).fetchall()
            index.sync(light, functools.partial(_load_for_index, conn, workspace_id, clearance, version))
            if index.size and (include_unreviewed or any(index.reviewed)):
                partitions.append(index)
        cache_index.enforce_budget()
    if not partitions:
        return {"hit": False}

    try:
        from rag_lab.retrieval.embedding_provider import get_embedding_model

        q_vec = get_embedding_model().embed_query(query)
        unit_query = cache_index.unit(q_vec) if q_vec else None
        if unit_query is None:
            return {"hit": False}
    except Exception as exc:
        return {"hit": False, "error": _lookup_failed(exc)}

    signature = _signature(query)
    with cache_index.LOCK:
        matches = [m for index in partitions for m in index.search(unit_query, threshold, signature, include_unreviewed)]
    matches.sort(key=lambda m: m.created, reverse=True)
    matches.sort(key=lambda m: -m.similarity)
    for match in matches[:8]:
        row = conn.execute(
            f"SELECT {_COLUMNS} FROM semantic_cache WHERE key = ? AND workspace_id = ? AND clearance = ? "
            "AND index_version = ? AND created_at >= ?;",
            (match.key, workspace_id, match.clearance, version, cutoff),
        ).fetchone()
        entry = _open_row(row) if row else None
        if not entry or entry["clearance"] != match.clearance or not entry["vector"]:
            continue
        if not include_unreviewed and not entry["reviewed"]:
            continue
        if _signature(entry["query"]) != signature:
            continue
        similarity = _cosine_similarity(q_vec, entry["vector"])
        if similarity >= threshold:
            return _hit(entry, "semantic", round(float(similarity), 4))
    return {"hit": False}


def _delete_where(sql_select: str, sql_delete: str, params: tuple, db_path: str | None, label: str) -> int:
    removed = 0
    try:
        with _open_db(db_path) as conn:
            for row in conn.execute(sql_select, params).fetchall():
                _l1_evict(row[0])
            removed = conn.execute(sql_delete, params).rowcount
            conn.commit()
    except Exception as exc:
        logger.warning("Cache cleanup failed (%s): %s. Entries stay on disk; reads still skip stale and expired ones.", label, exc)
    return removed


def prune_stale_cache(workspace_id: str, db_path: str | None = None) -> int:
    """Evict cached entries whose index_version does not match current workspace manifest."""
    params = (workspace_id, _index_version(workspace_id))
    cache_index.forget()
    return _delete_where(
        "SELECT key FROM semantic_cache WHERE workspace_id = ? AND index_version != ?;",
        "DELETE FROM semantic_cache WHERE workspace_id = ? AND index_version != ?;",
        params, db_path, f"pruning stale cache for {workspace_id}",
    )


def prune_cache(retention_days: int | None = None, db_path: str | None = None, now: datetime | None = None) -> int:
    """Prune cache entries older than the retention threshold."""
    retention_days = settings.retention_days if retention_days is None else retention_days
    cutoff = ((now or datetime.now(UTC)) - timedelta(days=retention_days)).isoformat(timespec="seconds")
    _prune_lookup_counts(cutoff[:10], db_path)
    return _delete_where(
        "SELECT key FROM semantic_cache WHERE created_at < ?;",
        "DELETE FROM semantic_cache WHERE created_at < ?;",
        (cutoff,), db_path, "pruning cache by retention",
    )


def _prune_lookup_counts(cutoff_day: str, db_path: str | None) -> None:
    try:
        with _open_db(db_path) as conn:
            conn.execute("DELETE FROM cache_lookups WHERE day < ?;", (cutoff_day,))
            conn.commit()
    except Exception as exc:
        logger.warning("Could not prune cache lookup counts: %s", exc)


def clear_workspace_cache(workspace_id: str, db_path: str | None = None) -> None:
    """Evict all cached entries belonging to a single workspace."""
    _delete_where(
        "SELECT key FROM semantic_cache WHERE workspace_id = ?;",
        "DELETE FROM semantic_cache WHERE workspace_id = ?;",
        (workspace_id,), db_path, f"clearing workspace cache for {workspace_id}",
    )


def clear_cache(db_path: str | None = None) -> None:
    """Wipe all cache entries and lookup counts, from memory and from the cache database."""
    _l1_clear()
    cache_index.forget()
    with _PENDING_LOCK:
        _PENDING_LOOKUPS.clear()
    try:
        with _open_db(db_path) as conn:
            conn.execute("DELETE FROM semantic_cache;")
            conn.execute("DELETE FROM cache_lookups;")
            conn.commit()
    except Exception as exc:
        logger.warning("Could not clear the cache: %s", exc)


def cache_backend_status() -> tuple[bool, str]:
    """(healthy, where) for `make status`. The shared backend is actually asked; cache_stats() would answer 0 entries."""
    if not _shared():
        return True, f"SQLite {settings.cache_db_path}"
    where = f"shared PostgreSQL {_db_identity(None).removeprefix('postgres://')}"
    try:
        with _open_db() as conn:
            conn.execute("SELECT 1")
    except Exception as exc:
        return False, f"{where} is unreachable ({type(exc).__name__}): nothing is cached or served from it"
    return True, where


def cache_stats(db_path: str | None = None) -> dict[str, Any]:
    """Retrieve cache entry counts, workspace distribution, and on-disk size."""
    path = Path(db_path or settings.cache_db_path)
    if not _shared() and not path.is_file():
        return {"total_entries": 0, "workspaces": {}, "bytes": 0, "lookups": {}, "hit_rate": None}

    total = 0
    size = 0
    workspaces: dict[str, int] = {}
    lookups: dict[str, int] = {}
    flush_lookup_counts(db_path)
    try:
        with _open_db(db_path) as conn:
            since = (datetime.now(UTC) - timedelta(days=30)).date().isoformat()
            lookups = {r[0]: int(r[1]) for r in conn.execute(
                "SELECT outcome, SUM(n) FROM cache_lookups WHERE day >= ? GROUP BY outcome;", (since,)).fetchall()}
            row = conn.execute("SELECT COUNT(*) FROM semantic_cache;").fetchone()
            total = row[0] if row else 0
            ws_rows = conn.execute(
                "SELECT workspace_id, COUNT(*) FROM semantic_cache GROUP BY workspace_id;"
            ).fetchall()
            workspaces = {r[0]: r[1] for r in ws_rows if r[0]}
            if _shared():
                size = int(conn.execute("SELECT pg_total_relation_size('semantic_cache');").fetchone()[0])  # type: ignore[index]
    except Exception as exc:
        logger.debug("Error fetching cache stats: %s", exc)

    answered = sum(lookups.values())
    hits = lookups.get("exact", 0) + lookups.get("semantic", 0)
    return {
        "total_entries": total,
        "workspaces": workspaces,
        "bytes": size if _shared() else (path.stat().st_size if path.exists() else 0),
        # Outcomes of the last 30 days: exact, semantic, miss, error. `hit_rate` is None until something was asked.
        "lookups": lookups,
        "hit_rate": round(hits / answered, 4) if answered else None,
    }


def _fetch_entry(conn: Any, key: str) -> dict[str, Any] | None:
    row = conn.execute(f"SELECT {_COLUMNS} FROM semantic_cache WHERE key = ?;", (key,)).fetchone()
    return _open_row(row) if row else None


class PersistentSemanticCache(collections.abc.MutableMapping):
    """Dict-like proxy providing backward-compatible access to SEMANTIC_CACHE."""

    def __getitem__(self, key: str) -> Any:
        hit, gen, _ = _l1_get(key)
        if hit:
            return gen
        try:
            with _open_db() as conn:
                entry = _fetch_entry(conn, key)
                if entry:
                    _l1_put(key, entry["generation"], entry["citations"], entry["reviewed"],
                            created_at=entry["created_at"], approved_by=entry["approved_by"])
                    return entry["generation"]
        except Exception:
            pass
        raise KeyError(key)

    def __setitem__(self, key: str, value: Any) -> None:
        """Keep the value in L1 and, when a row exists under this key, update its sealed answer.

        A new row cannot be written here: the mapping API does not know the key's workspace, clearance
        or index version, so a row sealed with placeholder fields could never be read back under the key."""
        _l1_put(key, str(value), [])
        try:
            with _open_db() as conn:
                row = conn.execute(f"SELECT {_COLUMNS} FROM semantic_cache WHERE key = ?;", (key,)).fetchone()
                entry = _open_row(row) if row else None
                if entry is None:
                    return
                aad = _aad(key, row[1], row[2], row[3])
                conn.execute(
                    "UPDATE semantic_cache SET generation = ? WHERE key = ?;",
                    (seal_text(str(value), aad), key),
                )
                conn.commit()
        except Exception as exc:
            logger.debug("PersistentSemanticCache setitem error: %s", exc)

    def __delitem__(self, key: str) -> None:
        _l1_evict(key)
        try:
            with _open_db() as conn:
                conn.execute("DELETE FROM semantic_cache WHERE key = ?;", (key,))
                conn.commit()
        except Exception:
            pass

    def __iter__(self):
        try:
            with _open_db() as conn:
                rows = conn.execute("SELECT key FROM semantic_cache;").fetchall()
                with _L1_LOCK:
                    keys = set(_L1_GENERATIONS.keys()) | {r[0] for r in rows}
                return iter(keys)
        except Exception:
            with _L1_LOCK:
                return iter(set(_L1_GENERATIONS.keys()))

    def __len__(self) -> int:
        try:
            with _open_db() as conn:
                row = conn.execute("SELECT COUNT(*) FROM semantic_cache;").fetchone()
                return row[0] if row else len(_L1_GENERATIONS)
        except Exception:
            with _L1_LOCK:
                return len(_L1_GENERATIONS)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        with _L1_LOCK:
            if key in _L1_GENERATIONS:
                return True
        try:
            with _open_db() as conn:
                row = conn.execute("SELECT 1 FROM semantic_cache WHERE key = ?;", (key,)).fetchone()
                return bool(row)
        except Exception:
            return False

    def clear(self) -> None:
        clear_cache()


class PersistentCitationsCache(collections.abc.MutableMapping):
    """Dict-like proxy providing backward-compatible access to SEMANTIC_CACHE_CITATIONS."""

    def __getitem__(self, key: str) -> list[str]:
        with _L1_LOCK:
            if key in _L1_CITATIONS:
                return _L1_CITATIONS[key]
        try:
            with _open_db() as conn:
                entry = _fetch_entry(conn, key)
                if entry and entry["citations"]:
                    _l1_citations_set(key, list(entry["citations"]))
                    return list(entry["citations"])
        except Exception:
            pass
        raise KeyError(key)

    def _rewrite(self, key: str, cites: list[str]) -> None:
        with _open_db() as conn:
            row = conn.execute(f"SELECT {_COLUMNS} FROM semantic_cache WHERE key = ?;", (key,)).fetchone()
            entry = _open_row(row) if row else None
            if entry is None:
                return
            aad = _aad(key, row[1], row[2], row[3])
            conn.execute(
                "UPDATE semantic_cache SET citations_json = ? WHERE key = ?;",
                (seal_text(json.dumps(cites), aad), key),
            )
            conn.commit()

    def __setitem__(self, key: str, value: list[str]) -> None:
        cites = list(value)
        _l1_citations_set(key, cites)
        try:
            self._rewrite(key, cites)
        except Exception as exc:
            logger.debug("PersistentCitationsCache setitem error: %s", exc)

    def __delitem__(self, key: str) -> None:
        with _L1_LOCK:
            _L1_CITATIONS.pop(key, None)
        try:
            self._rewrite(key, [])
        except Exception:
            pass

    def __iter__(self):
        with _L1_LOCK:
            return iter(set(_L1_CITATIONS.keys()))

    def __len__(self) -> int:
        with _L1_LOCK:
            return len(_L1_CITATIONS)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        with _L1_LOCK:
            return key in _L1_CITATIONS

    def clear(self) -> None:
        with _L1_LOCK:
            _L1_CITATIONS.clear()
