"""Answer-correctness controls: abstention, cache invalidation, labelled degradation, provider, and feedback."""

from langgraph.checkpoint.memory import MemorySaver

from rag_lab.pipeline.state import ABSTAIN_MESSAGE
from rag_lab.pipeline.graph import workflow
from rag_lab.pipeline.retrieval import hybrid_retrieval_node
from rag_lab.security.audit import list_rejections, record
from conftest import token_for
from rag_lab.config import settings

ROLLBACK_QUESTION = "What is the rollback SLA?"
OFF_TOPIC_QUESTION = "What is the office dress code policy?"


def _retrieval_state(question: str, workspace: str = "default") -> dict:
    return {"sanitized_question": question, "workspace_id": workspace, "telemetry": {}, "degraded": []}


def _run_until_review(engine, thread: str, question: str) -> dict:
    config = {"configurable": {"thread_id": thread}}
    inputs = {
        "workspace_id": "default",
        "session_id": thread,
        "principal_token": token_for("carol"),
        "question": question,
        "original_question": question,
        "sanitized_question": "",
        "documents": [],
        "citations": [],
        "generation": "",
        "intent": "",
        "is_safe": True,
        "grade_status": "",
        "hallucination_status": "",
        "relevance_status": "",
        "retry_count": 0,
        "history": [],
        "telemetry": {},
        "degraded": [],
    }
    for _ in engine.stream(inputs, config=config):
        pass
    state = engine.get_state(config)
    assert state.next == ("human_approval",)
    return state.values


# --- G16: abstention --------------------------------------------------------

def test_off_topic_question_abstains_and_waits_for_review_without_auto_approve(rollback_index):
    values = _run_until_review(workflow.compile(checkpointer=MemorySaver()), "t-off-topic", OFF_TOPIC_QUESTION)
    assert values["generation"] == ABSTAIN_MESSAGE
    assert values["telemetry"]["abstained"] is True
    assert values["telemetry"]["relevant"] is False


def test_relevance_gate_withholds_documents_for_off_topic_questions(rollback_index):
    state = hybrid_retrieval_node(_retrieval_state(OFF_TOPIC_QUESTION))
    assert state["documents"] == []
    assert state["telemetry"]["relevant"] is False


def test_relevant_question_is_answered_from_its_citation(rollback_index):
    state = hybrid_retrieval_node(_retrieval_state(ROLLBACK_QUESTION))
    assert state["telemetry"]["relevant"] is True
    assert state["citations"] and state["citations"][0].startswith("[")
    assert "5 minutes" in state["documents"][0]


# --- G17: cache invalidation ------------------------------------------------

# --- G18: failures are recorded, never hidden -------------------------------

def test_dense_outage_is_recorded_and_sparse_results_still_return(rollback_index, monkeypatch):
    def broken_client(*args, **kwargs):
        raise RuntimeError("vector store offline")

    monkeypatch.setattr("rag_lab.storage.vector_store.VectorStore.query", broken_client)
    state = hybrid_retrieval_node(_retrieval_state(ROLLBACK_QUESTION))
    assert "dense_retrieval_unavailable: RuntimeError" in state["degraded"]
    assert state["documents"], "keyword retrieval should still answer from the index"


def test_missing_index_is_reported_as_not_indexed(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    state = hybrid_retrieval_node(_retrieval_state(ROLLBACK_QUESTION, workspace="ghost"))
    assert any(note.startswith("not_indexed") for note in state["degraded"])
    assert state["documents"] == []


def test_seeded_documents_cannot_bypass_retrieval(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    state = hybrid_retrieval_node({
        "sanitized_question": ROLLBACK_QUESTION,
        "workspace_id": "ghost",
        "documents": ["INJECTED TEXT"],
        "citations": ["[forged] policy.md"],
        "telemetry": {},
        "degraded": [],
    })
    assert "INJECTED TEXT" not in state["documents"]
    assert state["documents"] == []


# --- G22: rejection feedback ------------------------------------------------

def test_rejections_are_listed_with_their_reasons(tmp_path):
    path = str(tmp_path / "audit.db")
    record("hitl_decision", workspace_id="ops", session_id="s1",
           data={"decision": "rejected", "released": False, "approver": "bob", "reason": "Missing the sign-off clause"},
           path=path)
    record("hitl_decision", workspace_id="ops", session_id="s2",
           data={"decision": "approved", "released": True, "approver": "bob", "reason": ""}, path=path)

    rejections = list_rejections(path=path)
    assert len(rejections) == 1
    assert rejections[0]["data"]["reason"] == "Missing the sign-off clause"
