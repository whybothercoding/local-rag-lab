"""Long-lived checkpointers: one connection per process, shared safely by concurrent sessions."""
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from langgraph.types import Command

from rag_lab.pipeline.graph import workflow
from rag_lab.storage.checkpointer import (
    close_checkpointer,
    fetch_checkpoint_threads,
    get_checkpointer,
    open_checkpointer,
)
from conftest import TEST_PASSWORD, token_for

UI = str(Path(__file__).resolve().parent.parent / "ui.py")


def _inputs(thread: str) -> dict:
    return {
        "workspace_id": "default",
        "session_id": thread,
        "principal_token": token_for("carol"),
        "question": "What is the rollback SLA?",
        "telemetry": {},
    }


def test_open_checkpointer_stays_open_until_closed(tmp_path):
    uri = f"sqlite:///{tmp_path / 'cp.db'}"
    saver = open_checkpointer(uri)
    engine = workflow.compile(checkpointer=saver)
    config = {"configurable": {"thread_id": "t-open"}}
    engine.update_state(config, {"question": "q"}, as_node="guardrail")
    assert engine.get_state(config).values["question"] == "q"

    close_checkpointer(saver)
    close_checkpointer(saver)  # idempotent
    with pytest.raises(sqlite3.ProgrammingError):
        engine.get_state(config)


def test_get_checkpointer_still_closes_on_exit(tmp_path):
    with get_checkpointer(uri=f"sqlite:///{tmp_path / 'cp.db'}") as saver:
        engine = workflow.compile(checkpointer=saver)
    with pytest.raises(sqlite3.ProgrammingError):
        engine.get_state({"configurable": {"thread_id": "after-close"}})


def test_failed_setup_does_not_leak_the_connection(tmp_path, monkeypatch):
    import rag_lab.storage.checkpointer as checkpointer
    closed = []

    real_connect = sqlite3.connect

    class Tracked:
        def __init__(self, *args, **kwargs):
            self._conn = real_connect(":memory:", check_same_thread=False)

        def close(self):
            closed.append(True)
            self._conn.close()

        def __getattr__(self, name):
            return getattr(self._conn, name)

    def broken_saver(conn):
        raise RuntimeError("setup failed")

    monkeypatch.setattr(checkpointer.sqlite3, "connect", lambda *a, **k: Tracked())
    monkeypatch.setattr(checkpointer, "_bound_sqlite_saver", broken_saver)
    with pytest.raises(RuntimeError, match="setup failed"):
        open_checkpointer(f"sqlite:///{tmp_path / 'cp.db'}")
    assert closed == [True]


def test_one_shared_sqlite_saver_serves_concurrent_sessions(tmp_path, rollback_index):
    """The UI shares one saver across browser sessions (threads). Each thread's sealed state stays its own."""
    uri = f"sqlite:///{tmp_path / 'shared.db'}"
    saver = open_checkpointer(uri)
    try:
        engine = workflow.compile(checkpointer=saver)
        threads = [f"ui-default-{i}" for i in range(8)]
        barrier = threading.Barrier(len(threads))

        def run(thread: str):
            barrier.wait()
            config = {"configurable": {"thread_id": thread}}
            for _ in engine.stream(_inputs(thread), config=config):
                pass
            return engine.get_state(config)

        with ThreadPoolExecutor(max_workers=len(threads)) as pool:
            states = list(pool.map(run, threads))

        assert all(s.next == ("human_approval",) for s in states)
        assert all(s.values["session_id"] == t for s, t in zip(states, threads))
        assert sorted(fetch_checkpoint_threads(uri=uri, prefix="ui-default-")) == sorted(threads)

        # Resuming one thread leaves the others paused.
        resume = {"decision": "approved", "approver_token": token_for("bob"), "reason": "ok"}
        first = {"configurable": {"thread_id": threads[0]}}
        for _ in engine.stream(Command(resume=resume), config=first):
            pass
        assert engine.get_state(first).next == ()
        assert engine.get_state({"configurable": {"thread_id": threads[1]}}).next == ("human_approval",)
    finally:
        close_checkpointer(saver)


def test_ui_opens_the_checkpointer_once_across_reruns(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import rag_lab.storage.checkpointer as checkpointer
    calls = []
    real_open = checkpointer.open_checkpointer

    def counting(*args, **kwargs):
        calls.append(args)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(checkpointer, "open_checkpointer", counting)
    st.cache_resource.clear()

    app = AppTest.from_file(UI, default_timeout=120).run()
    app.text_input[0].input("alice")
    app.text_input[1].input(TEST_PASSWORD)
    [b for b in app.button if b.label == "Sign in"][0].click().run()
    app.run()
    app.run()
    assert not app.exception
    assert len(calls) == 1, f"every rerun reopened the checkpointer: {len(calls)} opens"
    st.cache_resource.clear()


def test_clearing_the_ui_cache_closes_the_shared_connection(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    import rag_lab.storage.checkpointer as checkpointer
    opened = []
    real_open = checkpointer.open_checkpointer
    monkeypatch.setattr(checkpointer, "open_checkpointer", lambda *a, **k: opened.append(real_open(*a, **k)) or opened[-1])
    st.cache_resource.clear()

    app = AppTest.from_file(UI, default_timeout=120).run()
    app.text_input[0].input("alice")
    app.text_input[1].input(TEST_PASSWORD)
    [b for b in app.button if b.label == "Sign in"][0].click().run()
    assert not app.exception and len(opened) == 1

    st.cache_resource.clear()
    with pytest.raises(sqlite3.ProgrammingError):
        opened[0].get_tuple({"configurable": {"thread_id": "x", "checkpoint_ns": ""}})


def test_a_checkpoint_without_pending_writes_is_not_waiting_for_review():
    from rag_lab.storage.checkpointer import _is_waiting_for_review

    class Snapshot:
        pending_writes = None

    class Saver:
        def __init__(self, snapshot):
            self.snapshot = snapshot

        def get_tuple(self, config):
            return self.snapshot

    assert _is_waiting_for_review(Saver(Snapshot()), "t") is False
    assert _is_waiting_for_review(Saver(None), "t") is False


def test_a_leftover_server_uri_is_refused_not_replaced_by_the_default_file():
    with pytest.raises(ValueError, match="sqlite"):
        open_checkpointer("postgresql://user:pw@localhost:5432/db")


def test_prune_checkpoints_skips_undecryptable_thread_and_prunes_others(tmp_path):
    from rag_lab.storage.checkpointer import prune_checkpoints

    uri = f"sqlite:///{tmp_path / 'prune-corrupt.db'}"
    with get_checkpointer(uri=uri) as saver:
        engine = workflow.compile(checkpointer=saver)
        for tid in ("old-good", "old-corrupt"):
            engine.update_state({"configurable": {"thread_id": tid}}, {"question": tid}, as_node="guardrail")
        saver.conn.execute(  # type: ignore[attr-defined]
            "UPDATE checkpoints SET checkpoint = ? WHERE thread_id = 'old-corrupt'",
            (b"ENC2corrupted",),
        )
        saver.conn.commit()  # type: ignore[attr-defined]

    removed = prune_checkpoints(retention_days=0, uri=uri, now=9_999_999_999.0)
    assert removed == 1
    assert fetch_checkpoint_threads(uri=uri) == ["old-corrupt"]


def test_prune_checkpoints_does_not_delete_thread_resumed_during_inspection(tmp_path, monkeypatch):
    import rag_lab.storage.checkpointer as checkpointer

    uri = f"sqlite:///{tmp_path / 'prune-race.db'}"
    with get_checkpointer(uri=uri) as saver:
        engine = workflow.compile(checkpointer=saver)
        engine.update_state({"configurable": {"thread_id": "resumed"}}, {"question": "q1"}, as_node="guardrail")

    real_waiting = checkpointer._is_waiting_for_review

    def resume_during_check(saver, thread_id):
        result = real_waiting(saver, thread_id)
        if thread_id == "resumed":
            engine = workflow.compile(checkpointer=saver)
            engine.update_state({"configurable": {"thread_id": "resumed"}}, {"question": "q2"}, as_node="guardrail")
        return result

    monkeypatch.setattr(checkpointer, "_is_waiting_for_review", resume_during_check)
    removed = checkpointer.prune_checkpoints(retention_days=0, uri=uri, now=9_999_999_999.0)
    assert removed == 0
    assert fetch_checkpoint_threads(uri=uri) == ["resumed"]


def test_fetch_checkpoint_threads_propagates_non_missing_table_errors(tmp_path, monkeypatch):
    import rag_lab.storage.checkpointer as checkpointer

    db = tmp_path / "locked.db"
    db.write_bytes(b"")

    class LockedConn:
        def execute(self, *_a, **_k):
            raise sqlite3.OperationalError("database is locked")

        def close(self):
            pass

    monkeypatch.setattr(checkpointer.sqlite3, "connect", lambda *a, **k: LockedConn())
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        fetch_checkpoint_threads(uri=f"sqlite:///{db}")
