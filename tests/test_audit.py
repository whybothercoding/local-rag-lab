import hashlib
import sqlite3
import threading

import pytest

from rag_lab.security.audit import GENESIS_HASH, head_hash, list_events, record, verify_chain
from conftest import token_for


@pytest.fixture
def audit_path(tmp_path):
    return str(tmp_path / "audit.db")


def test_empty_log_verifies(audit_path):
    assert verify_chain(audit_path) == (True, None, 0)
    assert head_hash(audit_path) == GENESIS_HASH


def test_records_chain_and_verify(audit_path):
    record("query_received", workspace_id="ops", session_id="s1", data={"query": "rollback sla"}, path=audit_path)
    record("hitl_decision", workspace_id="ops", session_id="s1", data={"approver": "alice"}, path=audit_path)

    assert verify_chain(audit_path) == (True, None, 2)
    events = list_events(limit=10, path=audit_path)
    assert [e["event_type"] for e in events] == ["hitl_decision", "query_received"]
    assert events[0]["data"]["approver"] == "alice"


def test_update_and_delete_are_rejected_by_triggers(audit_path):
    record("query_received", workspace_id="ops", session_id="s1", data={}, path=audit_path)
    conn = sqlite3.connect(audit_path)
    with pytest.raises(sqlite3.Error, match="append-only"):
        conn.execute("UPDATE audit_events SET workspace_id = 'other'")
    with pytest.raises(sqlite3.Error, match="append-only"):
        conn.execute("DELETE FROM audit_events")
    conn.close()


def test_edit_is_detected_even_if_triggers_are_removed(audit_path):
    for i in range(3):
        record("query_received", workspace_id="ops", session_id="s1", data={"i": i}, path=audit_path)

    conn = sqlite3.connect(audit_path)
    conn.execute("DROP TRIGGER audit_events_no_update")
    conn.execute("UPDATE audit_events SET data = '{\"i\":99}' WHERE seq = 2")
    conn.commit()
    conn.close()

    ok, bad_seq, _ = verify_chain(audit_path)
    assert ok is False and bad_seq == 2


def test_deleted_middle_record_breaks_chain(audit_path):
    for i in range(3):
        record("query_received", workspace_id="ops", session_id="s1", data={"i": i}, path=audit_path)

    conn = sqlite3.connect(audit_path)
    conn.execute("DROP TRIGGER audit_events_no_delete")
    conn.execute("DELETE FROM audit_events WHERE seq = 2")
    conn.commit()
    conn.close()

    ok, bad_seq, _ = verify_chain(audit_path)
    assert ok is False and bad_seq == 3


def test_concurrent_writers_keep_chain_intact(audit_path):
    def writer(n: int) -> None:
        for i in range(15):
            record("query_received", workspace_id="ops", session_id=f"s{n}", data={"i": i}, path=audit_path)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert verify_chain(audit_path) == (True, None, 90)


def test_unwritable_location_raises(tmp_path):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("occupied")
    with pytest.raises(OSError):
        record("query_received", workspace_id="ops", session_id="s", data={}, path=str(blocker / "audit.db"))


def test_guardrail_audit_entry_contains_no_raw_pii():
    from rag_lab.pipeline.entry import guardrail_input_node

    guardrail_input_node({
        "question": "Please email alice@corp.com about the rollback",
        "workspace_id": "ops",
        "session_id": "s-redact",
        "principal_token": token_for("alice"),
        "telemetry": {},
    })

    event = list_events(limit=1, workspace_id="ops")[0]
    assert event["event_type"] == "query_received"
    assert event["data"]["status"] == "accepted"
    assert "alice@corp.com" not in str(event["data"])


def test_approval_without_approver_is_not_released(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node

    mocker.patch("rag_lab.pipeline.review.interrupt", side_effect=[
        {"decision": "approved"}, {"decision": "rejected", "approver_token": token_for("alice")}])
    state = {
        "workspace_id": "ops",
        "session_id": "s-noapprover",
        "sanitized_question": "what is the sla",
        "generation": "Under 5 minutes.",
        "citations": [],
        "history": [],
        "telemetry": {},
    }

    result = human_in_the_loop_node(state)

    assert "rejected by human compliance" in result["generation"].lower()
    event = list_events(limit=1, workspace_id="ops")[0]
    assert event["data"]["released"] is False
    refused = [e for e in list_events(limit=5, workspace_id="ops") if e["event_type"] == "hitl_approval_refused"]
    assert refused and "no approver identity" in refused[0]["data"]["reason"]


def test_session_audit_log_verifies():
    ok, bad_seq, count = verify_chain()
    assert ok, f"audit chain broken at seq {bad_seq}"
    assert count > 0


def test_harvest_feedback_creates_eval_candidates(tmp_path):
    import json
    from rag_lab.security.audit import harvest_feedback, main

    path = str(tmp_path / "audit.db")
    record(
        "hitl_decision",
        workspace_id="finance",
        session_id="s-harvest",
        data={
            "question": "What is the reimbursement limit?",
            "decision": "rejected",
            "released": False,
            "approver": "bob",
            "reason": "Missing travel per-diem clause",
            "citations": ["[chunk-1] expenses.md"],
        },
        path=path,
    )
    record(
        "hitl_decision",
        workspace_id="finance",
        session_id="s-approved",
        data={
            "question": "What is the Q3 date?",
            "decision": "approved",
            "released": True,
            "approver": "bob",
            "reason": "",
        },
        path=path,
    )

    candidates = harvest_feedback(path=path)
    assert len(candidates) == 1
    case = candidates[0]
    assert case["question"] == "What is the reimbursement limit?"
    assert case["workspace"] == "finance"
    assert case["expected_sources"] == ["expenses.md"]
    assert case["reviewer_reason"] == "Missing travel per-diem clause"
    assert case["split"] == "test"
    assert case["suite"] == "en"

    # Test CLI harvest --output
    out_file = tmp_path / "candidates.json"
    with pytest.MonkeyPatch.context() as signed_in:
        signed_in.setattr("rag_lab.security.access.getpass.getpass", lambda *a, **k: "correct-horse-battery")
        exit_code = main(["harvest", "-o", str(out_file), "--as", "alice"], path=path)
    assert exit_code == 0
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(written) == 1
    assert written[0]["id"] == case["id"]



def test_rejections_are_found_no_matter_how_many_decisions_come_after(audit_path, monkeypatch):
    """The scan pages backwards through the whole history: a rejection must stay reachable even when
    thousands of newer decisions exist (the old fixed cap hid everything past 10,000)."""
    import rag_lab.security.audit as audit

    record("hitl_decision", workspace_id="ops", session_id="s", data={"released": True}, path=audit_path)
    record("hitl_decision", workspace_id="ops", session_id="s", data={"released": False, "reason": "not grounded"}, path=audit_path)
    for _ in range(5):  # a small page in the test forces several pages of the same scan
        record("hitl_decision", workspace_id="ops", session_id="s", data={"released": True}, path=audit_path)
    monkeypatch.setattr(audit, "_REJECTION_PAGE", 2)

    rejections = audit.list_rejections(limit=10, path=audit_path)
    assert len(rejections) == 1
    assert rejections[0]["data"]["reason"] == "not grounded"


def test_concurrent_anchor_runs_keep_the_chain_intact(audit_path, tmp_path):
    """Two overlapping `make audit-anchor` runs must chain, not interleave: the read-modify-append
    holds an exclusive lock on the anchor file."""
    import threading

    from rag_lab.security.audit import anchor, verify_anchors

    anchor_path = str(tmp_path / "anchors.jsonl")
    record("query_received", workspace_id="ops", session_id="s", data={}, path=audit_path)
    threads = [threading.Thread(target=anchor, kwargs={"path": audit_path, "anchor_path": str(anchor_path)})
               for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    ok, problems, count = verify_anchors(audit_path, str(anchor_path))
    assert ok, problems
    assert count == 4


def test_an_insert_without_a_row_id_raises_before_the_commit(monkeypatch, tmp_path):
    """The fail-closed contract needs the check before COMMIT: an event that is durably stored but
    reported as failed would withhold the answer while the audit record exists."""
    import rag_lab.security.audit as audit

    calls: list[str] = []

    class FakeCursor:
        lastrowid = None

        def fetchone(self):
            return None

        def fetchall(self):
            return []

    class FakeConn:
        in_transaction = True

        def execute(self, *args, **kwargs):
            calls.append(str(args[0]))
            return FakeCursor()

        def executescript(self, *args, **kwargs):
            return None

        def close(self):
            pass

    monkeypatch.setattr(audit, "_open", lambda *a, **k: FakeConn())
    with pytest.raises(RuntimeError, match="no row id"):
        audit.record("query_received", workspace_id="ops", session_id="s", data={}, path=str(tmp_path / "a.db"))
    assert "COMMIT" not in calls, "nothing may be committed when the insert produced no row"
    assert "ROLLBACK" in calls, "the un-stored event must be rolled back"


def test_approved_decision_is_audited_with_answer_hash(mocker):
    from rag_lab.pipeline.review import human_in_the_loop_node

    mocker.patch(
        "rag_lab.pipeline.review.interrupt",
        return_value={"decision": "approved", "approver_token": token_for("alice"), "reason": "Checked against policy"},
    )
    state = {
        "workspace_id": "ops",
        "session_id": "s-approve",
        "sanitized_question": "what is the sla",
        "generation": "Under 5 minutes.",
        "citations": ["[c1] sla.md"],
        "history": [],
        "telemetry": {"groundedness_ratio": 0.8},
        "hallucination_status": "grounded",
        "relevance_status": "relevant",
    }

    result = human_in_the_loop_node(state)

    assert result["generation"] == "Under 5 minutes."
    event = list_events(limit=1, workspace_id="ops")[0]
    assert event["session_id"] == "s-approve"
    assert event["data"]["released"] is True
    assert event["data"]["approver"] == "alice"
    assert event["data"]["answer_sha256"] == hashlib.sha256(b"Under 5 minutes.").hexdigest()


def test_audit_main_honors_explicit_path_across_subcommands(tmp_path, monkeypatch, capsys):
    from rag_lab.config import settings
    from rag_lab.security import audit

    monkeypatch.setattr(settings, "anchor_path", str(tmp_path / "anchors.jsonl"))
    monkeypatch.setattr(settings, "audit_anchor_copy_dir", "")
    explicit = str(tmp_path / "explicit_audit.db")
    record("query_received", workspace_id="ops", session_id="s1", data={"q": "hi"}, path=explicit)
    expected_head = audit.head_hash(path=explicit)

    assert audit.main(["head"], path=explicit) == 0
    assert capsys.readouterr().out.strip() == expected_head

    assert audit.main(["verify"], path=explicit) == 0
    assert f"Head: {expected_head}" in capsys.readouterr().out
