"""Who sees what in saved conversations: a held answer stays with the reviewers, and a conversation belongs to one
account at one level of access."""
import sqlite3
import uuid
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from conftest import TEST_PASSWORD, token_for
from rag_lab.config import settings
from rag_lab.ingestion.ingest import ingest_workspace
from rag_lab.pipeline.entry import prepare_pipeline_input
from rag_lab.pipeline.graph import workflow
from rag_lab.security.access import account_id, add_user, delete_user, load_policy, owns_conversation, set_role
from rag_lab.security.audit import list_events
from rag_lab.storage.checkpointer import fetch_checkpoint_threads, get_checkpointer

UI = str(Path(__file__).resolve().parent.parent / "ui.py")
ANSWER = "Rollback SLA is strictly under 5 minutes."


@pytest.fixture
def company(tmp_path, monkeypatch):
    """The knowledge base the UI reads, with its own index and checkpoint database."""
    root = tmp_path / "kb"
    (root / "admins").mkdir(parents=True)
    (root / "admins" / "policy.md").write_text(ANSWER, encoding="utf-8")
    (root / "everyone").mkdir()
    (root / "everyone" / "policy.md").write_text(ANSWER, encoding="utf-8")
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(root))
    monkeypatch.setattr(settings, "db_uri", f"sqlite:///{tmp_path / 'checkpoints.db'}")
    assert ingest_workspace("company", str(root)).ok


@pytest.fixture
def erin():
    add_user("erin", TEST_PASSWORD, admin=True)
    yield "erin"
    if "erin" in load_policy()["users"]:
        delete_user("erin")


def _ask(name: str, question: str = "What is the rollback SLA?") -> str:
    """One question in a new conversation, filed as the UI files it. Returns the thread id."""
    thread = f"ui-company-{account_id(name)}-{uuid.uuid4().hex}"
    with get_checkpointer() as saver:
        inputs = prepare_pipeline_input(question=question, principal_token=token_for(name),
                                        workspace_id="company", session_id=thread)
        list(workflow.compile(checkpointer=saver).stream(inputs, config={"configurable": {"thread_id": thread}}))
    return thread


def _page(name: str) -> AppTest:
    app = AppTest.from_file(UI, default_timeout=120)
    app.query_params["session"] = token_for(name)
    app.run()
    assert not app.exception, app.exception
    return app


def _shown(app: AppTest) -> str:
    elements = [*app.text, *app.text_area, *app.markdown, *app.caption]
    return "\n".join(str(e.value) for e in elements)


def test_a_held_answer_is_shown_to_the_reviewer_and_not_to_the_person_who_asked(company):
    _ask("carol")  # held by the test setup
    requester = _page("carol")
    assert any("Awaiting" in i.value for i in requester.info)
    assert ANSWER not in _shown(requester)
    assert [t.value for t in _page("alice").text_area] == [ANSWER]


def test_a_demoted_administrator_no_longer_sees_earlier_conversations(company, erin):
    _ask(erin)
    assert ANSWER in _shown(_page(erin))
    set_role(erin, "employee")
    assert ANSWER not in _shown(_page(erin))


def test_a_new_account_with_an_old_name_does_not_see_the_old_conversations(company, erin):
    _ask(erin)
    with pytest.MonkeyPatch.context() as keep:  # as if removing the threads had failed
        keep.setattr("rag_lab.storage.checkpointer.delete_threads_of", lambda *a, **k: 0)
        delete_user(erin)
    add_user(erin, TEST_PASSWORD, admin=True)
    assert ANSWER not in _shown(_page(erin))


def test_deleting_an_account_removes_its_conversations(company, erin):
    thread = _ask(erin)
    assert fetch_checkpoint_threads() == [thread]
    delete_user(erin)
    assert fetch_checkpoint_threads() == []


def test_a_failed_removal_still_deletes_the_account_and_says_so(company, erin, monkeypatch):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    _ask(erin)
    monkeypatch.setattr("rag_lab.storage.checkpointer.delete_threads_of", broken)
    assert delete_user(erin) is None
    assert erin not in load_policy()["users"]
    assert list_events(limit=1, event_type="user_deleted")[0]["data"]["conversations_removed"] is None


def test_the_deletion_is_audited_with_how_many_conversations_went(company, erin):
    _ask(erin)
    assert delete_user(erin) == 1
    assert list_events(limit=1, event_type="user_deleted")[0]["data"]["conversations_removed"] == 1


def test_other_peoples_newer_conversations_do_not_push_yours_off_the_list(company, erin):
    _ask(erin)
    for _ in range(50):
        _ask("dave", "hello")
    assert ANSWER in _shown(_page(erin))


def test_a_new_chat_is_filed_under_the_account_that_has_it(company):
    app = _page("carol")
    assert app.query_params["thread"].startswith(f"ui-company-{account_id('carol')}-")


def test_a_conversation_belongs_only_to_the_same_account_id(erin):
    values = {"principal": erin, "principal_uid": account_id(erin), "principal_clearance": "secret"}
    assert owns_conversation(erin, values)
    assert not owns_conversation(erin, {**values, "principal_uid": "another-account"})
    assert not owns_conversation(erin, {k: v for k, v in values.items() if k != "principal_uid"})
