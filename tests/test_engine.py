
import pytest


from rag_lab.security.audit import list_events
from conftest import token_for
from rag_lab.pipeline.entry import guardrail_input_node, router_node
from rag_lab.pipeline.retrieval import reciprocal_rank_fusion
from rag_lab.pipeline.review import human_in_the_loop_node
from rag_lab.pipeline.state import REJECTION_NOTICE


def test_guardrail_redacts_email_and_phone():
    state = {
        "question": "Contact me at alice@corp.com or 555-123-4567 regarding the deploy.",
        "principal_token": token_for("alice"),
        "telemetry": {}
    }
    result = guardrail_input_node(state)
    assert result["is_safe"] is True
    assert "[REDACTED_EMAIL]" in result["sanitized_question"]
    assert "[REDACTED_PHONE]" in result["sanitized_question"]
    assert "alice@corp.com" not in result["sanitized_question"]
    assert "555-123-4567" not in result["sanitized_question"]


def test_router_chitchat_and_rag():
    for greeting in ("hello there", "hello!", "who are you?", "what can you do", "thank you!"):
        assert router_node({"sanitized_question": greeting})["intent"] == "chitchat"

    for domain_q in ("what is our expense policy?", "Hi, what is our Q4 tax policy?", "Thanks, show the rollback SLA"):
        assert router_node({"sanitized_question": domain_q})["intent"] == "rag"


def test_telemetry_recorded_in_nodes():
    state = {
        "question": "Hello world query",
        "sanitized_question": "hello world query",
        "workspace_id": "default",
        "principal_token": token_for("alice"),
        "telemetry": {}
    }
    res_guard = guardrail_input_node(state)
    assert "guardrail_latency_ms" in res_guard["telemetry"]


def test_hitl_node_approval_preserves_original_question_after_rewrite(mocker):
    mocker.patch("rag_lab.pipeline.review.interrupt", return_value={"decision": "approved", "approver_token": token_for("alice")})

    state = {
        "workspace_id": "default",
        "original_question": "What is the rollback SLA?",
        "sanitized_question": "what is the rollback sla? details overview",
        "generation": "Rollback SLA is strictly under 5 minutes.",
        "citations": ["[CHUNK-001] docs/company_policy.md"],
        "history": []
    }

    result = human_in_the_loop_node(state)
    assert result["history"][-1]["answer"] == "Rollback SLA is strictly under 5 minutes."
    assert result["history"][-1]["released"] is True


def test_hitl_node_rejection(mocker):
    mocker.patch("rag_lab.pipeline.review.interrupt", return_value="rejected")

    state = {
        "workspace_id": "default",
        "original_question": "Can I bypass deployment approvals?",
        "sanitized_question": "can i bypass deployment approvals?",
        "generation": "Yes, if you are an admin.",
        "citations": [],
        "history": []
    }

    result = human_in_the_loop_node(state)
    assert result["generation"] == REJECTION_NOTICE == "[RESPONSE REJECTED BY HUMAN COMPLIANCE]"
    assert result["citations"] == []
    assert result["degraded"] == []


def _held_state(**extra) -> dict:
    return {"workspace_id": "default", "original_question": "What is the rollback SLA?",
            "sanitized_question": "what is the rollback sla?", "generation": "Rollback SLA is strictly under 5 minutes.",
            "citations": [], "history": [], "degraded": ["conflicting_versions: a.md and b.md state different figures"], **extra}


@pytest.mark.parametrize("state", [
    {"principal": "alice"},                                              # a name with no token proves nothing
    {"principal": "alice", "principal_token": "forged.token"},
    {"principal_token": "EMPLOYEE"},
])
def test_only_a_verified_admin_skips_the_wait(mocker, state):
    if state.get("principal_token") == "EMPLOYEE":
        state = {"principal_token": token_for("carol")}
    interrupt = mocker.patch("rag_lab.pipeline.review.interrupt", side_effect=[
        {"decision": "approved", "approver_token": token_for("alice")},
        {"decision": "rejected", "approver_token": token_for("alice")}])
    human_in_the_loop_node(_held_state(**state))
    interrupt.assert_called()  # the answer waited for a reviewer (a refused self-approval asks again)


def test_reciprocal_rank_fusion_prefers_overlap():
    dense = [
        {"id": "doc_a", "content": "alpha", "citation": "[doc_a] alpha.txt"},
        {"id": "doc_b", "content": "beta", "citation": "[doc_b] beta.txt"},
    ]
    sparse = [
        {"id": "doc_c", "content": "gamma", "citation": "[doc_c] gamma.txt"},
        {"id": "doc_b", "content": "beta", "citation": "[doc_b] beta.txt"},
    ]

    fused = reciprocal_rank_fusion(dense, sparse, k=60, top_n=3)
    assert fused[0]["id"] == "doc_b"
    assert len(fused) == 3


def test_expanded_pii_redaction_and_false_positive_protection():
    from rag_lab.security.redaction import redact_pii

    # SSN, formatted US phone, international phone, email, and Luhn-valid Visa card are redacted
    sample = (
        "SSN 123-45-6789, phone (415) 555-2671, intl +44 20 7946 0958, "
        "card 4532 0151 1283 0366, IBAN DE89370400440532013000, "
        "order ID 1234567890."
    )
    redacted = redact_pii(sample)
    assert "123-45-6789" not in redacted and "[REDACTED_SSN]" in redacted
    assert "(415) 555-2671" not in redacted and "[REDACTED_PHONE]" in redacted
    assert "+44 20 7946 0958" not in redacted
    assert "4532 0151 1283 0366" not in redacted and "[REDACTED_CARD]" in redacted
    assert "DE89370400440532013000" not in redacted and "[REDACTED_IBAN]" in redacted
    assert redact_pii("IBAN de89370400440532013000") == "IBAN [REDACTED_IBAN]"
    # Plain 10-digit order ID without phone formatting is preserved
    assert "1234567890" in redacted


def test_an_admins_own_held_answer_is_released_marked_unverified_and_audited(mocker):
    interrupt = mocker.patch("rag_lab.pipeline.review.interrupt")
    result = human_in_the_loop_node(_held_state(principal_token=token_for("alice")))
    interrupt.assert_not_called()
    assert result["generation"] == "Rollback SLA is strictly under 5 minutes."
    assert result["degraded"][-1].startswith("Unverified:") and "conflicting_versions" in result["degraded"][-1]
    assert result["history"][-1]["unverified"] is True
    event = list_events(limit=1, workspace_id="default")[0]
    assert event["data"]["decision"] == "unverified" and event["data"]["released"] is True
    assert event["data"]["approver"] == ""
