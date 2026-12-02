import os
import stat

import pytest

from rag_lab.security.access import (
    add_user,
    authenticate,
    authorize,
    hash_password,
    list_users,
    verify_password,
    verify_token,
)
from rag_lab.security.audit import list_events
from conftest import TEST_PASSWORD, token_for
from rag_lab.config import settings


@pytest.fixture
def policy_path(tmp_path):
    return str(tmp_path / "access_policy.json")


def test_password_hash_round_trip():
    stored = hash_password(TEST_PASSWORD)
    assert stored.startswith("scrypt$")
    assert TEST_PASSWORD not in stored
    assert verify_password(TEST_PASSWORD, stored)
    assert not verify_password("wrong-password-entirely", stored)


def test_malformed_stored_hash_never_verifies():
    assert verify_password("anything", "") is False
    assert verify_password("anything", "plaintext") is False
    assert verify_password("anything", "md5$1$2$3$aa$bb") is False


def test_add_user_validates_input(policy_path):
    with pytest.raises(ValueError, match="at least"):
        add_user("erin", "short", path=policy_path)
    with pytest.raises(ValueError, match="Usernames"):
        add_user("Erin Smith!", TEST_PASSWORD, path=policy_path)
    add_user("erin", TEST_PASSWORD, path=policy_path)
    with pytest.raises(ValueError, match="already exists"):
        add_user("erin", TEST_PASSWORD, path=policy_path)


def test_authentication_accepts_only_the_right_password(policy_path):
    add_user("erin", TEST_PASSWORD, path=policy_path)
    assert authenticate("erin", TEST_PASSWORD, path=policy_path)
    assert authenticate("ERIN", TEST_PASSWORD, path=policy_path)
    assert not authenticate("erin", "not-the-password-at-all", path=policy_path)
    assert not authenticate("nobody", TEST_PASSWORD, path=policy_path)


def test_missing_policy_file_denies_everything(tmp_path):
    missing = str(tmp_path / "does-not-exist.json")
    assert not authorize("erin", "accounting", "query", path=missing)
    assert list_users(path=missing) == []


def test_unknown_permission_is_rejected(policy_path):
    add_user("erin", TEST_PASSWORD, path=policy_path)
    with pytest.raises(ValueError):
        authorize("erin", "accounting", "delete", path=policy_path)


def test_policy_file_is_owner_only_and_hashes_are_not_listed(policy_path):
    add_user("erin", TEST_PASSWORD, path=policy_path)
    assert stat.S_IMODE(os.stat(policy_path).st_mode) == 0o600
    listing = str(list_users(path=policy_path))
    assert "scrypt$" not in listing and "password" not in listing


def test_guardrail_denies_unauthorized_principal_before_retrieval(mocker):
    from rag_lab.pipeline.entry import guardrail_input_node

    retrieval = mocker.patch("rag_lab.pipeline.retrieval.hybrid_retrieval_node")
    result = guardrail_input_node({
        "question": "What is the Q4 roadmap?",
        "workspace_id": "default",
        "session_id": "s-denied",
        "principal_token": token_for("mallory"),  # no such account
        "telemetry": {},
    })

    assert result["is_safe"] is False
    assert "ACCESS DENIED" in result["generation"]
    retrieval.assert_not_called()
    event = list_events(limit=1, workspace_id="default")[0]
    assert event["event_type"] == "access_denied"
    assert event["data"]["principal"] == ""


def test_guardrail_allows_an_account():
    from rag_lab.pipeline.entry import guardrail_input_node

    result = guardrail_input_node({
        "question": "What is the Q4 roadmap?",
        "workspace_id": "default",
        "session_id": "s-allowed",
        "principal_token": token_for("carol"),
        "telemetry": {},
    })
    assert result["is_safe"] is True
    assert result["principal"] == "carol"


def test_guardrail_denies_anonymous_caller():
    from rag_lab.pipeline.entry import guardrail_input_node

    result = guardrail_input_node({"question": "hello", "workspace_id": "default", "telemetry": {}})
    assert result["is_safe"] is False


def test_guardrail_ignores_a_bare_name_without_a_token():
    from rag_lab.pipeline.entry import guardrail_input_node

    result = guardrail_input_node({
        "question": "hello",
        "workspace_id": "default",
        "principal": "alice",
        "telemetry": {},
    })
    assert result["is_safe"] is False


def test_an_employee_cannot_release_an_answer(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node

    mocker.patch("rag_lab.pipeline.review.interrupt", side_effect=[
        {"decision": "approved", "approver_token": token_for("dave")}, {"decision": "rejected", "approver_token": token_for("bob")}])
    result = human_in_the_loop_node({
        "workspace_id": "default",
        "principal": "carol",
        "sanitized_question": "what is the roadmap",
        "generation": "EU and North American SME logistics.",
        "citations": [],
        "history": [],
        "telemetry": {},
    })
    assert "rejected by human compliance" in result["generation"].lower()
    refused = [e for e in list_events(limit=5, workspace_id="default") if e["event_type"] == "hitl_approval_refused"]
    assert refused and "lacks review permission" in refused[0]["data"]["reason"]
    assert list_events(limit=1, workspace_id="default")[0]["data"]["released"] is False


def test_requester_cannot_approve_their_own_query(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node

    mocker.patch("rag_lab.pipeline.review.interrupt", side_effect=[
        {"decision": "approved", "approver_token": token_for("bob")}, {"decision": "rejected", "approver_token": token_for("alice")}])
    result = human_in_the_loop_node({
        "workspace_id": "default",
        "principal": "bob",
        "sanitized_question": "what is the roadmap",
        "generation": "EU and North American SME logistics.",
        "citations": [],
        "history": [],
        "telemetry": {},
    })
    assert "rejected by human compliance" in result["generation"].lower()
    refused = [e for e in list_events(limit=5, workspace_id="default") if e["event_type"] == "hitl_approval_refused"]
    assert refused and refused[0]["data"]["reason"] == "self-approval"


def test_a_refused_approval_leaves_the_answer_waiting_for_a_valid_reviewer(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node

    asks = mocker.patch("rag_lab.pipeline.review.interrupt", side_effect=[
        {"decision": "approved", "approver_token": "not-a-token"},
        {"decision": "approved", "approver_token": token_for("bob")}])
    result = human_in_the_loop_node({
        "workspace_id": "default",
        "principal": "carol",
        "sanitized_question": "what is the roadmap",
        "generation": "EU and North American SME logistics.",
        "citations": [],
        "history": [],
        "telemetry": {},
    })
    assert asks.call_count == 2
    assert result["generation"] == "EU and North American SME logistics."


def test_reviewer_can_approve_another_users_query(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node

    mocker.patch("rag_lab.pipeline.review.interrupt", return_value={"decision": "approved", "approver_token": token_for("bob")})
    result = human_in_the_loop_node({
        "workspace_id": "default",
        "principal": "carol",
        "sanitized_question": "what is the roadmap",
        "generation": "EU and North American SME logistics.",
        "citations": [],
        "history": [],
        "telemetry": {},
    })
    assert result["generation"] == "EU and North American SME logistics."
    event = list_events(limit=1, workspace_id="default")[0]
    assert event["data"]["released"] is True
    assert event["data"]["approver"] == "bob"


def _confirm_reviewer(state, preset):
    """The two steps the review command takes before it shows anything."""
    import rag_lab.ops.approve as approve

    name = approve.sign_in_reviewer(preset)
    approve.check_may_review(state, name)
    return approve.issue_token(name)


@pytest.fixture
def thread_state():
    from types import SimpleNamespace

    return SimpleNamespace(values={"workspace_id": "default"})


def test_cli_reviewer_signs_in_with_correct_password(mocker, thread_state, capsys):
    mocker.patch("rag_lab.ops.approve.getpass.getpass", return_value=TEST_PASSWORD)
    assert verify_token(_confirm_reviewer(thread_state, "bob")) == "bob"
    assert "Forgot the password" in capsys.readouterr().out


def test_cli_reviewer_gets_attempts_left_and_can_retry(mocker, thread_state, capsys):
    mocker.patch("rag_lab.ops.approve.getpass.getpass", side_effect=["wrong-password-value", TEST_PASSWORD])
    assert verify_token(_confirm_reviewer(thread_state, "bob")) == "bob"
    assert "Attempts left: 2" in capsys.readouterr().out


def test_cli_reviewer_is_refused_after_three_failures(mocker, thread_state):
    prompt = mocker.patch("rag_lab.ops.approve.getpass.getpass", return_value="wrong-password-value")
    with pytest.raises(SystemExit, match="too many times"):
        _confirm_reviewer(thread_state, "bob")
    assert prompt.call_count == 3


def test_cli_reviewer_can_cancel_without_recording_anything(mocker, thread_state):
    mocker.patch("rag_lab.ops.approve.getpass.getpass", side_effect=KeyboardInterrupt)
    with pytest.raises(SystemExit, match="Cancelled"):
        _confirm_reviewer(thread_state, "bob")


def test_cli_reviewer_needs_review_grant_even_with_correct_password(mocker, thread_state):
    mocker.patch("rag_lab.ops.approve.getpass.getpass", return_value=TEST_PASSWORD)
    with pytest.raises(SystemExit, match="no review permission"):
        _confirm_reviewer(thread_state, "carol")


def test_cli_reviewer_cannot_approve_own_query(mocker):
    from types import SimpleNamespace

    mocker.patch("rag_lab.ops.approve.getpass.getpass", return_value=TEST_PASSWORD)
    own_state = SimpleNamespace(values={"workspace_id": "default", "principal": "bob"})
    with pytest.raises(SystemExit, match="Separation of Duties"):
        _confirm_reviewer(own_state, "bob")


def test_password_reset_requires_an_existing_account(policy_path):
    from rag_lab.security.access import set_password

    with pytest.raises(ValueError, match="does not exist"):
        set_password("nobody", "a-new-long-password", path=policy_path)


def test_adding_an_existing_user_points_to_password_reset(policy_path):
    add_user("erin", TEST_PASSWORD, path=policy_path)
    with pytest.raises(ValueError, match="set-password ACCOUNT=erin"):
        add_user("erin", TEST_PASSWORD, path=policy_path)


def test_delete_nonexistent_user_raises(policy_path):
    from rag_lab.security.access import delete_user

    with pytest.raises(ValueError, match="does not exist"):
        delete_user("ghost_user", path=policy_path)


def test_reset_users_removes_all_accounts(policy_path):
    from rag_lab.security.access import load_policy, reset_users

    add_user("user_a", TEST_PASSWORD, path=policy_path)
    add_user("user_b", TEST_PASSWORD, path=policy_path)
    assert len(list_users(path=policy_path)) == 2

    reset_users(path=policy_path)

    assert list_users(path=policy_path) == []
    policy = load_policy(path=policy_path)
    assert policy["users"] == {}


def test_cli_delete_and_reset_user_commands(policy_path, monkeypatch, capsys):
    import rag_lab.security.access as access
    monkeypatch.setattr(settings, "access_policy_path", policy_path)
    monkeypatch.setattr("rag_lab.security.access.getpass.getpass", lambda _="": TEST_PASSWORD)
    add_user("alice", TEST_PASSWORD, admin=True, path=policy_path)
    add_user("erin", TEST_PASSWORD, path=policy_path)

    # Without --as, CLI refuses mutation
    assert access.main(["delete-user", "erin", "-y"]) == 1

    # Cancelled deletion
    monkeypatch.setattr("builtins.input", lambda _: "n")
    ret = access.main(["--as", "alice", "delete-user", "erin"])
    assert ret == 0
    assert "erin" in [u["username"] for u in list_users(path=policy_path)]

    # Confirmed deletion with -y
    ret = access.main(["--as", "alice", "delete-user", "erin", "-y"])
    assert ret == 0
    assert "erin" not in [u["username"] for u in list_users(path=policy_path)]

    # Cannot delete the last administrator
    assert access.main(["--as", "alice", "delete-user", "alice", "-y"]) == 1

    # Reset users with -y
    add_user("frank", TEST_PASSWORD, path=policy_path)
    ret = access.main(["--as", "alice", "reset-users", "-y"])
    assert ret == 0
    assert list_users(path=policy_path) == []


def test_cli_reviewer_rejects_empty_account_name(mocker, thread_state):
    mocker.patch("builtins.input", return_value="   ")
    with pytest.raises(SystemExit, match="Account name is required"):
        _confirm_reviewer(thread_state, None)


def test_approve_list_inspect_and_process_decision(mocker, capsys):
    import rag_lab.ops.approve as approve
    from types import SimpleNamespace

    interrupt_obj = SimpleNamespace(
        value={
            "action": "verify_and_approve_rag_response",
            "question": "What is the rollback SLA?",
            "candidate_answer": "5 minutes for Tier-1.",
            "citations": ["runbook.md (chunk 0)"],
        }
    )
    paused_state = SimpleNamespace(
        next=("human_approval",),
        tasks=[SimpleNamespace(interrupts=[interrupt_obj])],
        values={
            "workspace_id": "default",
            "principal": "carol",
            "original_question": "What is the rollback SLA?",
            "generation": "5 minutes for Tier-1.",
            "citations": ["runbook.md (chunk 0)"],
            "degraded": ["reranker_skipped"],
        },
    )
    done_state = SimpleNamespace(
        next=(),
        tasks=[],
        values={"workspace_id": "default", "generation": "5 minutes for Tier-1."},
    )

    fake_app = mocker.MagicMock()

    def get_state_side_effect(config):
        tid = config["configurable"]["thread_id"]
        if tid == "thread-pending":
            return paused_state
        return done_state

    fake_app.get_state.side_effect = get_state_side_effect
    fake_app.stream.return_value = [{"human_approval": {"generation": "5 minutes for Tier-1."}}]
    mocker.patch("rag_lab.ops.approve.fetch_checkpoint_threads", return_value=["thread-pending", "thread-done"])

    # 1. list_pending_threads finds only paused threads with active interrupts
    pending = approve.list_pending_threads(fake_app)
    assert pending == ["thread-pending"]

    # 2. inspect_thread returns state for paused thread and None for non-paused thread
    assert approve.inspect_thread(fake_app, "thread-pending") is paused_state
    out = capsys.readouterr().out
    assert "PENDING AUDIT FOR THREAD: thread-pending" in out
    assert "reranker_skipped" in out
    assert "5 minutes for Tier-1." in out

    assert approve.inspect_thread(fake_app, "thread-done") is None
    assert "not awaiting approval" in capsys.readouterr().out

    # 3. process_decision streams Command(resume=...) and prints final state
    fake_app.get_state.side_effect = [paused_state, done_state]
    approve.process_decision(fake_app, "thread-pending", "approved", token_for("bob"), reason="Looks accurate")
    assert fake_app.stream.called
    assert "EXECUTION RESUMED & COMPLETED" in capsys.readouterr().out


def test_approve_main_cli_modes(mocker, monkeypatch, capsys):
    import rag_lab.ops.approve as approve
    from contextlib import contextmanager
    from types import SimpleNamespace

    interrupt_obj = SimpleNamespace(
        value={
            "action": "verify_and_approve_rag_response",
            "question": "Q?",
            "candidate_answer": "A.",
            "citations": [],
        }
    )
    paused_state = SimpleNamespace(
        next=("human_approval",),
        tasks=[SimpleNamespace(interrupts=[interrupt_obj])],
        values={"workspace_id": "default", "principal": "carol", "generation": "A."},
    )
    done_state = SimpleNamespace(next=(), tasks=[], values={"workspace_id": "default", "generation": "A."})

    fake_app = mocker.MagicMock()
    fake_app.stream.return_value = [{"human_approval": {"generation": "A."}}]

    @contextmanager
    def dummy_checkpointer():
        yield mocker.MagicMock()

    mocker.patch("rag_lab.ops.approve.get_checkpointer", dummy_checkpointer)
    mocker.patch("rag_lab.ops.approve.workflow.compile", return_value=fake_app)
    mocker.patch("rag_lab.ops.approve.getpass.getpass", return_value=TEST_PASSWORD)

    # Mode 1: --list with pending thread and with empty queue
    mocker.patch("rag_lab.ops.approve.fetch_checkpoint_threads", return_value=["t-1"])
    fake_app.get_state.return_value = paused_state
    monkeypatch.setattr("sys.argv", ["approve.py", "--list", "--approver", "bob"])
    approve.main()
    assert "1. t-1" in capsys.readouterr().out

    mocker.patch("rag_lab.ops.approve.fetch_checkpoint_threads", return_value=[])
    monkeypatch.setattr("sys.argv", ["approve.py", "--list", "--approver", "bob"])
    approve.main()
    assert "No threads currently paused" in capsys.readouterr().out

    # Mode 2: --thread & --action on a valid pending thread
    fake_app.get_state.side_effect = [paused_state, paused_state, done_state]
    monkeypatch.setattr(
        "sys.argv",
        ["approve.py", "--thread", "t-1", "--action", "approved", "--approver", "bob", "--reason", "LGTM"],
    )
    approve.main()
    assert "EXECUTION RESUMED & COMPLETED" in capsys.readouterr().out

    # Mode 2: --thread & --action on a non-pending thread exits with code 1
    fake_app.get_state.side_effect = None
    fake_app.get_state.return_value = done_state
    monkeypatch.setattr("sys.argv", ["approve.py", "--thread", "t-done", "--action", "approved", "--approver", "bob"])
    with pytest.raises(SystemExit) as excinfo:
        approve.main()
    assert excinfo.value.code == 1

    # Mode 3: Interactive auto-select when no pending threads exist exits with code 0
    mocker.patch("rag_lab.ops.approve.fetch_checkpoint_threads", return_value=[])
    monkeypatch.setattr("sys.argv", ["approve.py", "--approver", "bob"])
    with pytest.raises(SystemExit) as excinfo:
        approve.main()
    assert excinfo.value.code == 0

    # Mode 3: Interactive auto-select with 'r' (reject) and 'q' (abort)
    mocker.patch("rag_lab.ops.approve.fetch_checkpoint_threads", return_value=["t-1"])
    fake_app.get_state.side_effect = [paused_state, paused_state, paused_state, done_state]
    monkeypatch.setattr("sys.argv", ["approve.py", "--approver", "bob"])
    monkeypatch.setattr("builtins.input", lambda _: "r")
    approve.main()
    assert "EXECUTION RESUMED & COMPLETED" in capsys.readouterr().out

    fake_app.get_state.side_effect = [paused_state, paused_state]
    monkeypatch.setattr("builtins.input", lambda _: "q")
    approve.main()
    assert "Aborted without changes." in capsys.readouterr().out


def _abstention_state(degraded: list[str]) -> dict:
    from rag_lab.pipeline.state import ABSTAIN_MESSAGE

    return {
        "workspace_id": "default",
        "principal": "dave",
        "principal_clearance": "public",
        "original_question": "Unanswerable question?",
        "sanitized_question": "unanswerable question?",
        "generation": ABSTAIN_MESSAGE,
        "citations": [],
        "hallucination_status": "grounded",
        "relevance_status": "relevant",
        "degraded": degraded,
        "history": [],
        "telemetry": {"abstained": True},
    }


def test_clean_abstention_still_releases_for_an_auto_approve_account(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node
    from rag_lab.pipeline.state import ABSTAIN_MESSAGE

    interrupt = mocker.patch("rag_lab.pipeline.review.interrupt")
    # A workspace that was never indexed is only labelled, not blocking: it still releases on its own.
    result = human_in_the_loop_node(_abstention_state(["not_indexed: the documents have not been indexed yet"]))
    interrupt.assert_not_called()
    assert result["generation"] == ABSTAIN_MESSAGE


@pytest.mark.parametrize(
    "note",
    [
        "dense_retrieval_unavailable: RuntimeError",
        "sparse_retrieval_unavailable: the keyword index is missing; re-index the workspace",
        "conflicting_versions: a.md and b.md state different figures",
        "rerank_unavailable: RuntimeError; results use the initial ranking",
    ],
)
def test_abstention_after_broken_retrieval_goes_to_a_person(mocker, note):
    """'Nothing found' from a search that was broken or tampered with must not release on auto_approve alone."""
    from rag_lab.pipeline.review import human_in_the_loop_node

    interrupt = mocker.patch(
        "rag_lab.pipeline.review.interrupt",
        return_value={"decision": "approved", "approver_token": token_for("alice")},
    )
    human_in_the_loop_node(_abstention_state([note]))
    interrupt.assert_called_once()
    assert note in interrupt.call_args.args[0]["review_reasons"]


def test_incomplete_or_conflicting_evidence_holds_the_answer(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node

    interrupt = mocker.patch("rag_lab.pipeline.review.interrupt",
                             return_value={"decision": "approved", "approver_token": token_for("alice")})
    result = human_in_the_loop_node({
        "workspace_id": "default", "principal": "dave", "principal_clearance": "public",
        "sanitized_question": "what is the sla", "generation": "Unverified claim after circuit break.",
        "citations": ["[c1] doc.md"], "degraded": ["conflicting_versions: a.md and b.md state different figures"], "history": [], "telemetry": {},
    })
    interrupt.assert_called_once()
    assert result["generation"] == "Unverified claim after circuit break."
    event = list_events(limit=1, workspace_id="default")[0]
    assert event["data"]["approver"] == "alice"
    assert event["data"]["review_reasons"] == ["conflicting_versions: a.md and b.md state different figures"]


def test_an_employee_cannot_approve_an_answer(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node

    mocker.patch("rag_lab.pipeline.review.interrupt", side_effect=[
        {"decision": "approved", "approver_token": token_for("dave")}, {"decision": "rejected", "approver_token": token_for("alice")}])
    result = human_in_the_loop_node({
        "workspace_id": "default", "principal": "carol", "principal_clearance": "public",
        "sanitized_question": "q", "generation": "Answer.", "citations": [], "degraded": [], "history": [], "telemetry": {},
    })
    assert "rejected by human compliance" in result["generation"].lower()
