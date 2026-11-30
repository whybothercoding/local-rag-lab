"""Follow-up questions: detection, standalone rewriting, safety of the rewrite, and history bookkeeping."""
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from conftest import token_for
from rag_lab.pipeline.context import (
    _heuristic_rewrite,
    contextualize_node,
    looks_like_follow_up,
    released_turns,
)
from rag_lab.pipeline.graph import workflow

TURN = {"question": "On which days are production deployments scheduled?", "answer": "Tuesday and Thursday.",
        "released": True}


@pytest.mark.parametrize("question", [
    "And between which hours?", "What about weekends?", "And for longer flights?",
    "What was his primary salary?", "When did he leave the company?",
])
def test_follow_ups_are_recognised(question):
    assert looks_like_follow_up(question)


@pytest.mark.parametrize("question", [
    "What is the standard production deployment time window?",
    "What is the minimum password length?",
])
def test_self_contained_questions_are_not_rewritten(question):
    assert not looks_like_follow_up(question)
    out = contextualize_node({"original_question": question, "history": [TURN], "telemetry": {}})
    assert "original_question" not in out and out["telemetry"]["contextualized"] is False


def test_only_released_dict_turns_count_as_context():
    history = ["Assistant: legacy answer", {"question": "q1", "answer": "", "released": False}, TURN]
    assert released_turns(history) == [TURN]
    unreleased = contextualize_node({"original_question": "And between which hours?",
                                     "history": [{"question": "q", "answer": "a", "released": False}], "telemetry": {}})
    assert unreleased["telemetry"]["contextualized"] is False


def test_keyword_rewrite_carries_the_previous_subject():
    rewritten = _heuristic_rewrite("And between which hours?", TURN["question"])
    assert rewritten.startswith("And between which hours?")
    assert "deployments" in rewritten and "production" in rewritten


def test_deterministic_contextualize_rewrites_and_audits():
    out = contextualize_node({"original_question": "And between which hours?", "history": [TURN],
                              "telemetry": {}, "workspace_id": "default"})
    assert "deployments" in out["original_question"]
    assert out["sanitized_question"] == out["original_question"]
    assert out["telemetry"]["contextualize_method"] == "keywords"


class _Model:
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, prompt):
        return AIMessage(content=self.reply)


def _use_model(monkeypatch, reply):
    monkeypatch.setattr("rag_lab.pipeline.llm_provider.get_chat_llm", lambda: _Model(reply))
    monkeypatch.setattr("rag_lab.pipeline.llm_provider.llm_is_fallback", lambda llm: False)


# --- the compiled graph ------------------------------------------------------------------

def _ask(engine, thread, question, user="erin"):
    config = {"configurable": {"thread_id": thread}}
    for _ in engine.stream({"workspace_id": "default", "session_id": thread, "principal_token": token_for(user),
                            "question": question, "telemetry": {}}, config=config):
        pass
    return engine.get_state(config)


@pytest.fixture
def auto_user():
    from rag_lab.security.access import add_user, delete_user

    add_user("erin", "correct-horse-battery")
    yield "erin"
    delete_user("erin")


def test_conversation_records_released_turns_and_rewrites_the_follow_up(rollback_index, auto_user):
    engine = workflow.compile(checkpointer=MemorySaver())
    first = _ask(engine, "conv", "What is the rollback SLA?")
    assert first.next == ()
    turn = first.values["history"][-1]
    assert (turn["question"], turn["asked"], turn["released"]) == ("What is the rollback SLA?", "What is the rollback SLA?", True)
    assert turn["answer"] == first.values["generation"] and turn["quotes"] == first.values["quotes"]

    second = _ask(engine, "conv", "And is it strict?")
    assert second.values["asked_question"] == "And is it strict?"
    assert "rollback" in second.values["original_question"]
    assert len(second.values["history"]) == 2


def test_review_payload_shows_the_literal_and_the_standalone_question(rollback_index, auto_user, monkeypatch):
    import conftest

    engine = workflow.compile(checkpointer=MemorySaver())
    _ask(engine, "conv-r", "What is the rollback SLA?")
    monkeypatch.setattr(conftest, "HELD_ACCOUNTS", {"erin"})  # the follow-up now waits for a reviewer
    paused = _ask(engine, "conv-r", "And is it strict?")
    payload = paused.tasks[0].interrupts[0].value
    assert payload["asked_question"] == "And is it strict?"
    assert "rollback" in payload["question"]


def test_chitchat_in_existing_thread_is_not_rewritten(rollback_index, auto_user):
    engine = workflow.compile(checkpointer=MemorySaver())
    _ask(engine, "conv-chat", "What is the rollback SLA?")
    greeting = _ask(engine, "conv-chat", "thanks")
    assert greeting.values["intent"] == "chitchat"
    assert greeting.values["original_question"] == "thanks"
    assert greeting.values["telemetry"].get("contextualized") is False
