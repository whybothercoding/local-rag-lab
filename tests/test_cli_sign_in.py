"""Commands that print questions, answers or reasons ask who is reading first."""
import sys

import pytest

from conftest import TEST_PASSWORD, token_for
from rag_lab.ops import approve
from rag_lab.pipeline.entry import prepare_pipeline_input
from rag_lab.pipeline.graph import workflow
from rag_lab.security import access, audit
from rag_lab.storage.checkpointer import get_checkpointer

ANSWER = "Rollback SLA is strictly under 5 minutes."


@pytest.fixture(autouse=True)
def _own_audit_log(tmp_path, monkeypatch):
    """Wrong passwords here must not lock the shared test accounts out for other tests."""
    from rag_lab.config import settings

    monkeypatch.setattr(settings, "audit_db_path", str(tmp_path / "audit.db"))
    monkeypatch.setattr(settings, "anchor_path", str(tmp_path / "anchors.jsonl"))


@pytest.fixture
def held(rollback_index, tmp_path, monkeypatch):
    """One answer waiting for review, asked by bob."""
    from rag_lab.config import settings

    monkeypatch.setattr(settings, "db_uri", f"sqlite:///{tmp_path / 'checkpoints.db'}")
    from rag_lab.pipeline import review

    real = review.authorize
    monkeypatch.setattr(review, "authorize", lambda u, w, p, path=None: p != "auto_approve" and real(u, w, p, path))
    monkeypatch.setattr(review, "is_admin", lambda *a, **k: False)
    with get_checkpointer() as saver:
        inputs = prepare_pipeline_input(question="What is the rollback SLA?", principal_token=token_for("bob"),
                                        workspace_id="default", session_id="held-1")
        list(workflow.compile(checkpointer=saver).stream(inputs, config={"configurable": {"thread_id": "held-1"}}))


def _run(monkeypatch, *arguments: str, password: str = TEST_PASSWORD) -> None:
    monkeypatch.setattr(approve.getpass, "getpass", lambda *a, **k: password)
    monkeypatch.setattr(sys, "argv", ["approve.py", *arguments])
    monkeypatch.setattr("builtins.input", lambda *a: "q")
    approve.main()


@pytest.mark.parametrize("arguments", [("--thread", "held-1"), ("--thread", "held-1", "--action", "approved"), ()])
def test_a_wrong_password_shows_nothing_of_a_held_answer(held, monkeypatch, capsys, arguments):
    with pytest.raises(SystemExit):
        _run(monkeypatch, *arguments, "--approver", "alice", password="wrong-password-value")
    assert ANSWER not in capsys.readouterr().out


@pytest.mark.parametrize("who", ["carol", "bob"])  # an employee, and the person who asked
def test_only_another_reviewer_is_shown_a_held_answer(held, monkeypatch, capsys, who):
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--thread", "held-1", "--approver", who)
    assert ANSWER not in capsys.readouterr().out


def test_a_signed_in_reviewer_sees_it_and_lists_only_what_they_may_decide(held, monkeypatch, capsys):
    _run(monkeypatch, "--thread", "held-1", "--approver", "alice")
    assert ANSWER in capsys.readouterr().out
    _run(monkeypatch, "--list", "--approver", "alice")
    assert "held-1" in capsys.readouterr().out
    _run(monkeypatch, "--list", "--approver", "bob")
    assert "held-1" not in capsys.readouterr().out


@pytest.mark.parametrize("command", ["tail", "export", "feedback", "harvest"])
def test_reading_the_audit_log_needs_an_administrator(command, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        audit.main([command])  # no account named
    for who, password in (("alice", "wrong-password-value"), ("carol", TEST_PASSWORD)):
        monkeypatch.setattr(access.getpass, "getpass", lambda *a, _p=password, **k: _p)
        capsys.readouterr()
        assert audit.main([command, "--as", who]) == 1
        assert capsys.readouterr().out == ""
    monkeypatch.setattr(access.getpass, "getpass", lambda *a, **k: TEST_PASSWORD)
    assert audit.main([command, "--as", "alice"]) == 0
