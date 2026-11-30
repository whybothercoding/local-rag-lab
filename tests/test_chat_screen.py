"""The chat screen: an answer is only ever shown under the question it answers, no second question can be sent while
one is being answered, and New Chat starts a new chat."""
import uuid
from pathlib import Path

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from conftest import token_for
from rag_lab.config import settings
from rag_lab.ingestion.ingest import ingest_workspace
from rag_lab.pipeline.entry import prepare_pipeline_input
from rag_lab.pipeline.graph import workflow
from rag_lab.security.access import account_id, refresh_token
from rag_lab.storage.checkpointer import get_checkpointer

UI = str(Path(__file__).resolve().parent.parent / "ui.py")
ANSWER = "Rollback SLA is strictly under 5 minutes."
QUESTION = "What is the rollback SLA?"


@pytest.fixture
def company(tmp_path, monkeypatch):
    root = tmp_path / "kb"
    (root / "everyone").mkdir(parents=True)
    (root / "everyone" / "policy.md").write_text(ANSWER, encoding="utf-8")
    (root / "admins").mkdir()
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(root))
    monkeypatch.setattr(settings, "db_uri", f"sqlite:///{tmp_path / 'checkpoints.db'}")
    assert ingest_workspace("company", str(root)).ok


def _page(name: str) -> AppTest:
    app = AppTest.from_file(UI, default_timeout=120)
    app.query_params["session"] = refresh_token(token_for(name))
    app.run()
    assert not app.exception, app.exception
    return app


def _ask(app: AppTest, question: str) -> None:
    app.chat_input[0].set_value(question).run()
    assert not app.exception, app.exception


def _chat(app: AppTest) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in app.session_state["messages"]]


def _run_pipeline(name: str, question: str, turn_id: str, thread: str) -> None:
    with get_checkpointer() as saver:
        inputs = prepare_pipeline_input(question=question, principal_token=token_for(name), workspace_id="company",
                                        session_id=thread, turn_id=turn_id)
        list(workflow.compile(checkpointer=saver).stream(inputs, config={"configurable": {"thread_id": thread}}))


def test_a_finished_answer_is_never_shown_under_another_question(company):
    app = _page("dave")
    _ask(app, QUESTION)
    unanswered = {"role": "user", "content": "How much does a brake bleed cost?", "turn_id": "never-run"}
    app.session_state["messages"] = [*app.session_state["messages"], unanswered]
    app.run()
    assert _chat(app)[-1] == ("user", unanswered["content"]), "the previous answer was attached to a new question"


def test_an_answer_finished_after_the_screen_was_interrupted_still_arrives_once(company):
    app = _page("dave")
    thread, turn = app.session_state["thread_id"], uuid.uuid4().hex
    app.session_state["messages"] = [{"role": "user", "content": QUESTION, "turn_id": turn}]
    _run_pipeline("dave", QUESTION, turn, thread)
    app.run()
    app.run()
    assert _chat(app) == [("user", QUESTION), ("assistant", ANSWER)]


@pytest.mark.parametrize("question", [QUESTION, "Rollback SLA? Mail me at a@b.example"])
def test_every_question_gets_its_own_answer_even_repeated_or_with_personal_data(company, question):
    app = _page("dave")
    _ask(app, question)
    _ask(app, question)
    assert [role for role, _ in _chat(app)] == ["user", "assistant", "user", "assistant"]


def test_the_box_closes_while_a_question_is_being_answered(company, monkeypatch):
    """Streamlit closes it in the browser (submit_mode), which AppTest cannot show: the setting is what is checked."""
    modes: list[object] = []
    real = streamlit.chat_input

    def chat_input(*args, **kwargs):
        modes.append(kwargs.get("submit_mode"))
        return real(*args, **kwargs)

    monkeypatch.setattr(streamlit, "chat_input", chat_input)
    _ask(_page("dave"), QUESTION)
    assert modes and set(modes) == {"disable"}


def test_an_answer_approved_elsewhere_appears_once_under_its_question(company):
    app = _page("carol")  # carol's answers wait for review in the tests
    _ask(app, QUESTION)
    thread = app.session_state["thread_id"]
    reloaded = _page("carol")
    assert _chat(reloaded) == [("user", QUESTION)]
    from langgraph.types import Command

    with get_checkpointer() as saver:
        list(workflow.compile(checkpointer=saver).stream(
            Command(resume={"decision": "approved", "approver_token": token_for("alice"), "reason": ""}),
            config={"configurable": {"thread_id": thread}}))
    reloaded.run()
    reloaded.run()
    assert _chat(reloaded) == [("user", QUESTION), ("assistant", ANSWER)]


def test_new_chat_starts_a_new_chat_after_a_reload(company):
    _run_pipeline("dave", QUESTION, "t1", f"ui-company-{account_id('dave')}-old")
    app = _page("dave")
    assert _chat(app)
    app.button(key="new_chat_btn").click().run()
    assert not app.exception, app.exception
    assert _chat(app) == []
    _ask(app, QUESTION)
    assert len(_chat(app)) == 2 and not app.session_state["thread_id"].endswith("-old")


def test_the_conversation_list_never_carries_an_old_pick_into_a_new_chat(company):
    """The browser keeps a widget's last value, which AppTest does not: so the list must be another widget."""
    _run_pipeline("dave", QUESTION, "t1", f"ui-company-{account_id('dave')}-old")
    app = _page("dave")
    before = app.sidebar.selectbox[0].key
    app.button(key="new_chat_btn").click().run()
    assert app.sidebar.selectbox[0].key != before
    chosen = app.session_state["thread_id"]
    _ask(app, QUESTION)
    assert app.session_state["thread_id"] == chosen
    picker = app.sidebar.selectbox[0]
    assert len(picker.options) == 2
    picker.select_index(1 - picker.index).run()
    assert app.session_state["thread_id"] != chosen, "picking an older conversation still works"


@pytest.mark.parametrize("stopped_after", [1, 3])
def test_a_pipeline_stopped_by_another_click_is_finished(company, stopped_after):
    """Any button pressed while an answer is produced stops the run between two stages."""
    app = _page("dave")
    thread, turn = app.session_state["thread_id"], uuid.uuid4().hex
    app.session_state["messages"] = [{"role": "user", "content": QUESTION, "turn_id": turn}]
    with get_checkpointer() as saver:
        inputs = prepare_pipeline_input(question=QUESTION, principal_token=token_for("dave"), workspace_id="company",
                                        session_id=thread, turn_id=turn)
        stages = workflow.compile(checkpointer=saver).stream(inputs, config={"configurable": {"thread_id": thread}})
        for _ in range(stopped_after):
            next(stages)
        stages.close()
    app.run()
    app.run()
    assert not app.exception, app.exception
    assert _chat(app) == [("user", QUESTION), ("assistant", ANSWER)]
    assert not [w for w in app.warning if "Candidate answer paused" in w.value]


def test_a_run_still_in_progress_is_waited_for_not_run_twice(company, monkeypatch):
    """A redrawn screen can start while the earlier run is still working."""
    import threading
    import time

    from rag_lab.pipeline import quotes
    from rag_lab.security.audit import export_events
    from rag_lab.ui import turns

    selecting, real = threading.Event(), quotes._chat

    def slow(*args, **kwargs):
        selecting.set()
        time.sleep(0.5)
        return real(*args, **kwargs)

    monkeypatch.setattr(quotes, "_chat", slow)
    thread, turn = f"ui-company-{account_id('dave')}-twice", uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread}}
    with get_checkpointer() as saver:
        engine = workflow.compile(checkpointer=saver)
        inputs = prepare_pipeline_input(question=QUESTION, principal_token=token_for("dave"), workspace_id="company",
                                        session_id=thread, turn_id=turn)
        first = threading.Thread(target=turns.ask, args=(engine, inputs, config))
        first.start()
        assert selecting.wait(30)
        turns.finish(engine, config, turn)
        first.join()
        history = engine.get_state(config).values["history"]
    ran = [e["event_type"] for e in export_events() if e["session_id"] == thread]
    assert (ran.count("retrieval"), ran.count("hitl_decision"), len(history)) == (1, 1, 1), ran


def test_conversations_that_open_with_the_same_question_have_different_titles(company):
    """The browser names a picked conversation by its title: with two alike it could open the other one, and the
    question just typed was lost."""
    for turn in ("a", "b", "c"):
        _run_pipeline("dave", QUESTION, turn, f"ui-company-{account_id('dave')}-{turn}")
    app = _page("dave")
    app.button(key="new_chat_btn").click().run()
    titles = app.sidebar.selectbox[0].options
    assert len(titles) == 4 and len(set(titles)) == 4, titles


def _break(monkeypatch, stage: str) -> list[str]:
    """The audit write of one stage fails, as with a full disk; returns what was attempted."""
    import importlib

    attempts: list[str] = []

    def refuse(event: str, **_kwargs):
        attempts.append(event)
        raise OSError("no space left on device")

    monkeypatch.setattr(importlib.import_module(f"rag_lab.pipeline.{stage}"), "audit_record", refuse)
    return attempts


# "retrieval" fails in the middle of the run; "review" fails in the review stage, with an answer already generated.
@pytest.mark.parametrize("stage", ["retrieval", "review"])
def test_a_failing_stage_is_reported_once_and_the_chat_stays_usable(company, monkeypatch, stage):
    from rag_lab.ui.turns import FAILED_NOTICE

    app = _page("dave")
    with monkeypatch.context() as broken:
        attempts = _break(broken, stage)
        _ask(app, QUESTION)
        app.run()
        app.run()
        assert not app.exception, app.exception
        assert len(attempts) == 1, "a stage that raised was run again by itself"
        assert _chat(app) == [("user", QUESTION), ("assistant", FAILED_NOTICE)]
        assert not app.chat_input[0].proto.disabled
        assert not [w for w in app.warning if "Candidate answer paused" in w.value]
    _ask(app, QUESTION)
    assert _chat(app)[-1] == ("assistant", ANSWER)


@pytest.mark.parametrize("stage", ["retrieval", "review"])
def test_reloading_a_failed_conversation_shows_no_answer_that_was_never_released(company, monkeypatch, stage):
    from rag_lab.ui.turns import FAILED_NOTICE

    with monkeypatch.context() as broken:
        _break(broken, stage)
        _ask(_page("dave"), QUESTION)
        reloaded = _page("dave")
        assert _chat(reloaded) == [("user", QUESTION), ("assistant", FAILED_NOTICE)]
        assert not [label for label in reloaded.sidebar.selectbox[0].options if "Answered" in label]


def test_turns_locks_are_evicted_after_completion(company):
    from rag_lab.ui import turns

    turns._LOCKS.clear()
    _run_pipeline("dave", QUESTION, "t-evict", f"ui-company-{account_id('dave')}-evict")
    assert turns._LOCKS == {}
