"""What an administrator sees and does: each held line with its source, each warning once, one decision per held
answer, and no initial password left in the form."""
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from langgraph.types import Command
from streamlit.testing.v1 import AppTest

from conftest import TEST_PASSWORD, token_for
from rag_lab.config import settings
from rag_lab.ingestion.ingest import ingest_workspace
from rag_lab.ops.approve import process_decision
from rag_lab.pipeline.entry import prepare_pipeline_input
from rag_lab.pipeline.graph import workflow
from rag_lab.security.access import account_id, delete_user, load_policy, refresh_token
from rag_lab.security.audit import export_events
from rag_lab.storage.checkpointer import get_checkpointer
from rag_lab.ui import turns

UI = str(Path(__file__).resolve().parent.parent / "ui.py")


@pytest.fixture
def conflicting(tmp_path, monkeypatch):
    """Two versions of one policy, so the answer is held."""
    root = tmp_path / "kb"
    (root / "everyone").mkdir(parents=True)
    (root / "admins").mkdir()
    for year, days in (("2024", 22), ("2026", 25)):
        (root / "everyone" / f"holiday_{year}.md").write_text(
            f"# Holiday {year}\n\nStaff receive {days} days of paid holiday per year.\n", encoding="utf-8")
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(root))
    monkeypatch.setattr(settings, "db_uri", f"sqlite:///{tmp_path / 'checkpoints.db'}")
    assert ingest_workspace("company", str(root)).ok
    thread = f"ui-company-{account_id('carol')}-held"
    with get_checkpointer() as saver:
        inputs = prepare_pipeline_input(question="How many days of paid holiday per year?", principal_token=token_for("carol"),
                                        workspace_id="company", session_id=thread)
        list(workflow.compile(checkpointer=saver).stream(inputs, config={"configurable": {"thread_id": thread}}))
    return thread


def _page(name: str) -> AppTest:
    app = AppTest.from_file(UI, default_timeout=120)
    app.query_params["session"] = refresh_token(token_for(name))
    app.run()
    assert not app.exception, app.exception
    return app


def test_a_reviewer_sees_which_file_each_held_line_comes_from_and_each_warning_once(conflicting):
    app = _page("alice")
    shown = [t.value for t in app.text]
    for year, days in (("2024", 22), ("2026", 25)):
        at = shown.index(f"Staff receive {days} days of paid holiday per year.")
        assert f"holiday_{year}.md" in shown[at + 1], shown
    everything = "\n".join(shown + [w.value for w in app.warning])
    assert everything.replace("\\", "").count("state different figures") == 1, everything


def test_a_held_answer_is_decided_once_however_many_reviewers_press(conflicting):
    config = {"configurable": {"thread_id": conflicting}}
    with get_checkpointer() as saver:
        engine = workflow.compile(checkpointer=saver)
        for reviewer, decision in (("alice", "approved"), ("bob", "rejected")):
            turns.decide(engine, Command(resume={"decision": decision, "approver_token": token_for(reviewer), "reason": ""}),
                         config)
        answer = engine.get_state(config).values["generation"]
    decisions = [e["data"]["decision"] for e in export_events() if e["session_id"] == conflicting and e["event_type"] == "hitl_decision"]
    assert decisions == ["approved"] and "days of paid holiday" in answer


def test_a_decision_waits_for_another_process_and_is_not_made_twice(conflicting):
    config = {"configurable": {"thread_id": conflicting}}

    def recorded():  # the audit log outlives a test, and the thread name repeats
        return [e for e in export_events() if e["session_id"] == conflicting and e["event_type"] == "hitl_decision"]

    before = len(recorded())
    holder = subprocess.Popen(
        [sys.executable, "-c", "from rag_lab.storage.checkpointer import review_lock\n"
                               "with review_lock():\n    print('held', flush=True)\n    input()"],
        env={**os.environ, "DB_URI": settings.db_uri}, cwd=Path(UI).parent,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with get_checkpointer() as saver:
            engine = workflow.compile(checkpointer=saver)
            command = Command(resume={"decision": "approved", "approver_token": token_for("alice"), "reason": ""})
            both = [threading.Thread(target=turns.decide, args=(engine, command, config)),
                    threading.Thread(target=process_decision, args=(engine, conflicting, "rejected", token_for("bob")))]
            for thread in both:
                thread.start()
            for thread in both:
                thread.join(timeout=1)
            assert all(thread.is_alive() for thread in both), "neither may decide while another process is deciding"
            holder.communicate("\n", timeout=30)
            for thread in both:
                thread.join(timeout=60)
            assert not any(thread.is_alive() for thread in both)
    finally:
        holder.kill()
        holder.wait()
    assert len(recorded()) == before + 1


def test_the_new_account_form_is_emptied_once_the_account_exists():
    app = _page("alice")
    try:
        app.text_input(key="new_user_name").input("uiform").run()
        app.text_input(key="new_user_pass").input("short").run()
        app.button(key="create_user_btn").click().run()
        assert app.text_input(key="new_user_name").value == "uiform", "kept after a refusal, to be corrected"
        app.text_input(key="new_user_pass").input(TEST_PASSWORD).run()
        app.button(key="create_user_btn").click().run()
        assert not app.exception, app.exception
        assert "uiform" in load_policy()["users"]
        assert (app.text_input(key="new_user_name").value, app.text_input(key="new_user_pass").value) == ("", "")
        assert any("Created employee 'uiform'" in s.value.replace("\\", "") for s in app.sidebar.success)
    finally:
        delete_user("uiform")


def test_the_review_queue_says_who_asked_what(conflicting):
    options = _page("alice").selectbox(key="queue_pick").options
    assert options == [f"carol: How many days of paid holiday per y... · {conflicting[-4:]}"], options


def _decide(thread: str, decision: str, question: str = "") -> None:
    """Ask `question` first when given, then decide the answer that is held."""
    config = {"configurable": {"thread_id": thread}}
    with get_checkpointer() as saver:
        engine = workflow.compile(checkpointer=saver)
        if question:
            turns.ask(engine, prepare_pipeline_input(question=question, principal_token=token_for("carol"),
                                                     workspace_id="company", session_id=thread), config)
        turns.decide(engine, Command(resume={"decision": decision, "approver_token": token_for("alice"), "reason": ""}),
                     config)


def test_an_earlier_answer_keeps_its_warnings_and_citations_after_a_reload(conflicting):
    _decide(conflicting, "approved")
    _decide(conflicting, "approved", "How many days of paid holiday do staff receive?")
    first, second = [m for m in _page("carol").session_state["messages"] if m["role"] == "assistant"]
    for answer in (first, second):
        assert any(note.startswith("conflicting_versions") for note in answer["degraded"]), answer
        assert answer["citations"], answer


def test_a_rejected_conversation_is_not_listed_as_answered(conflicting):
    _decide(conflicting, "rejected")
    labels = _page("carol").sidebar.selectbox[0].options
    assert any("Rejected" in label for label in labels) and not any("Answered" in label for label in labels), labels


def test_a_refused_approval_releases_nothing_and_keeps_the_answer_waiting(mocker):
    from rag_lab.ui import turns

    engine = mocker.Mock()
    engine.get_state.return_value = mocker.Mock(next=("human_approval",))
    assert turns.still_held(engine, {}) is True
    engine.get_state.return_value = mocker.Mock(next=())
    assert turns.still_held(engine, {}) is False
