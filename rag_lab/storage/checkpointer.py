"""The checkpoint store: embedded SQLite, with Write-Ahead Logging and a busy timeout for concurrent sessions.

Checkpoint state is sealed at rest with EncryptedSerde (see vault.py).
"""
from __future__ import annotations

import logging
import os
import sqlite3
import time
from typing import cast
from contextlib import closing, contextmanager
from pathlib import Path
from collections.abc import Generator

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver

from rag_lab.config import ROOT, settings
from rag_lab.security.vault import EncryptedSerde, bind_thread

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger("checkpointer")

_UUID6_EPOCH_OFFSET = 0x01B21DD213814000  # 100 ns ticks from 1582-10-15 to 1970-01-01


def get_sqlite_path(uri: str | None = None) -> str:
    """Resolve and ensure parent directories for SQLite checkpoint file."""
    target = uri if uri is not None else settings.db_uri
    if "://" in target and not target.startswith("sqlite://"):
        # A leftover server URI must not silently become the default file.
        raise ValueError("DB_URI must be a sqlite:/// path; other databases are not supported.")
    if target.startswith("sqlite:///"):
        raw_path = target[len("sqlite:///"):]
    elif target.startswith("sqlite://"):
        raw_path = target[len("sqlite://"):]
    else:
        raw_path = str(ROOT / "data" / "checkpoints.db")

    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():  # created owner-only, as the index is; SQLite gives its -wal and -shm files the same mode
        os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    return str(path)


@contextmanager
def review_lock() -> Generator[None, None, None]:
    """One review decision at a time, across the app and `make approve|reject|review`: check and resume inside it."""
    handle = os.open(get_sqlite_path() + ".review.lock", os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        if fcntl is not None:  # platforms without flock keep the app's own lock only
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield
    finally:
        os.close(handle)  # releases the lock


def checkpoint_time(checkpoint_id: str) -> float:
    """Unix time a checkpoint was written. LangGraph ids are UUID6, so the time is readable without decrypting."""
    digits = checkpoint_id.replace("-", "")
    ticks = int(digits[0:8] + digits[8:12] + digits[13:16], 16)
    return (ticks - _UUID6_EPOCH_OFFSET) / 1e7


def _thread_of(config) -> str | None:
    thread = ((config or {}).get("configurable") or {}).get("thread_id")
    return None if thread is None else str(thread)


class _ThreadBound:
    """Mixin: every saver call runs with its thread bound, so sealed state only opens for that thread."""

    def put(self, config, *args, **kwargs):
        with bind_thread(_thread_of(config) or ""):
            return super().put(config, *args, **kwargs)  # type: ignore[misc]

    def put_writes(self, config, *args, **kwargs):
        with bind_thread(_thread_of(config) or ""):
            return super().put_writes(config, *args, **kwargs)  # type: ignore[misc]

    def get_tuple(self, config):
        with bind_thread(_thread_of(config) or ""):
            return super().get_tuple(config)  # type: ignore[misc]

    def list(self, config, *args, **kwargs):
        thread = _thread_of(config)
        if thread is None:
            yield from super().list(config, *args, **kwargs)  # type: ignore[misc]
            return
        with bind_thread(thread):
            yield from super().list(config, *args, **kwargs)  # type: ignore[misc]


def _bound_sqlite_saver(conn: sqlite3.Connection) -> BaseCheckpointSaver:
    from langgraph.checkpoint.sqlite import SqliteSaver

    class BoundSqliteSaver(_ThreadBound, SqliteSaver):
        pass

    return BoundSqliteSaver(conn, serde=EncryptedSerde())


# The connection each open checkpointer owns, closed by close_checkpointer.
_OWNED: dict[int, object] = {}


def open_checkpointer(uri: str | None = None) -> BaseCheckpointSaver:
    """Open an initialized, encrypting checkpointer that stays open until close_checkpointer.

    For long-lived processes (the UI server): one SQLite connection serves every request. SqliteSaver serializes
    access to its connection with its own lock, so it is safe to share.
    """
    target = uri if uri is not None else settings.db_uri
    db_path = get_sqlite_path(target)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    try:
        saver = _bound_sqlite_saver(conn)
        saver.setup()  # type: ignore[attr-defined]  # SqliteSaver.setup; the base class has none
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
        except Exception as exc:
            logger.debug("SQLite PRAGMA tuning: %s", exc)
    except BaseException:
        conn.close()
        raise
    _OWNED[id(saver)] = conn
    return saver


def close_checkpointer(saver: BaseCheckpointSaver) -> None:
    """Close the connection an open_checkpointer saver owns. Safe to call twice."""
    owned = _OWNED.pop(id(saver), None)
    if owned is not None:
        owned.close()  # type: ignore[attr-defined]


@contextmanager
def get_checkpointer(uri: str | None = None) -> Generator[BaseCheckpointSaver, None, None]:
    """Context manager yielding an initialized, encrypting checkpointer ready for LangGraph.

    For one-shot commands. Long-lived servers use open_checkpointer once instead.
    """
    saver = open_checkpointer(uri)
    try:
        yield saver
    finally:
        close_checkpointer(saver)


def fetch_checkpoint_threads(uri: str | None = None, prefix: str | None = None, limit: int | None = None) -> list[str]:
    """Distinct thread IDs in the checkpoint database.

    With a prefix, only matching threads are returned. With a limit, the most recently active
    threads come first (checkpoint IDs are time-ordered), so callers do not decrypt every thread.
    Without either, IDs are sorted alphabetically.
    """
    escaped = None
    if prefix:
        escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    where = " WHERE thread_id LIKE ? ESCAPE '\\'" if escaped else ""
    order = " ORDER BY MAX(checkpoint_id) DESC" if limit else " ORDER BY thread_id"
    tail = f" LIMIT {int(limit)}" if limit else ""

    db_path = get_sqlite_path(uri if uri is not None else settings.db_uri)
    if not Path(db_path).exists():
        return []
    query = f"SELECT thread_id FROM checkpoints{where} GROUP BY thread_id{order}{tail};"  # nosec B608 - fixed clauses
    with closing(sqlite3.connect(db_path, timeout=10)) as conn:
        try:
            cursor = conn.execute(query, (escaped,) if escaped else ())
        except sqlite3.OperationalError as exc:
            if "no such table" in str(exc).lower():
                return []
            raise
        return [row[0] for row in cursor.fetchall()]


def _is_waiting_for_review(saver: BaseCheckpointSaver, thread_id: str) -> bool:
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    snapshot = saver.get_tuple(cast(RunnableConfig, config))
    # pending_writes is optional on a checkpoint tuple; a thread with none is simply not waiting.
    return snapshot is not None and any(
        channel == "__interrupt__" for _, channel, _ in (snapshot.pending_writes or ())
    )


def _delete_thread(conn: sqlite3.Connection, thread_id: str) -> None:
    conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
    conn.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))


def delete_threads_of(usernames: set[str], uri: str | None = None) -> int:
    """Delete every thread these accounts started, waiting ones included. Returns the number removed."""
    target = uri if uri is not None else settings.db_uri
    threads = fetch_checkpoint_threads(uri=target)
    if not threads:
        return 0
    removed = 0
    with get_checkpointer(uri=target) as saver:
        for thread_id in threads:
            try:
                snapshot = saver.get_tuple(cast(RunnableConfig, {"configurable": {"thread_id": thread_id}}))
            except Exception:
                logger.warning("Could not read thread %s; it stays until retention removes it", thread_id, exc_info=True)
                continue
            if snapshot and snapshot.checkpoint["channel_values"].get("principal") in usernames:
                _delete_thread(saver.conn, thread_id)  # type: ignore[attr-defined]
                removed += 1
        saver.conn.commit()  # type: ignore[attr-defined]
    return removed


def prune_checkpoints(retention_days: int, uri: str | None = None, now: float | None = None) -> int:
    """Delete whole threads whose newest checkpoint is older than the retention period.

    Threads that are waiting for a human decision are never deleted, however old they are.
    Returns the number of threads removed.
    """
    target = uri if uri is not None else settings.db_uri
    cutoff = (now if now is not None else time.time()) - retention_days * 86400
    removed = 0

    db_path = get_sqlite_path(target)
    if not Path(db_path).exists():
        return 0
    with get_checkpointer(uri=target) as saver:
        conn = saver.conn  # type: ignore[attr-defined]
        latest = conn.execute("SELECT thread_id, MAX(checkpoint_id) FROM checkpoints GROUP BY thread_id").fetchall()
        candidates: list[tuple[str, str]] = []
        for thread_id, newest_id in latest:
            if checkpoint_time(newest_id) >= cutoff:
                continue
            try:
                waiting = _is_waiting_for_review(saver, thread_id)
            except Exception:
                logger.warning("Could not inspect thread %s during retention; skipping", thread_id, exc_info=True)
                continue
            if not waiting:
                candidates.append((thread_id, newest_id))
        if candidates:
            if conn.in_transaction:
                conn.commit()
            conn.execute("BEGIN IMMEDIATE")
            try:
                for thread_id, newest_id in candidates:
                    row = conn.execute(
                        "SELECT MAX(checkpoint_id) FROM checkpoints WHERE thread_id = ?",
                        (thread_id,),
                    ).fetchone()
                    if row is not None and row[0] == newest_id:
                        _delete_thread(conn, thread_id)
                        removed += 1
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
    return removed
