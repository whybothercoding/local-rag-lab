"""The two roles and the invariants that protect them."""
import json
import threading

import pytest

from rag_lab.security.access import (
    PolicyIntegrityError,
    add_user,
    allowed_workspaces,
    authorize,
    delete_user,
    get_user_clearance,
    issue_token,
    list_users,
    load_policy,
    reset_users,
    revoke_sessions,
    set_password,
    set_role,
    verify_token,
)
from conftest import TEST_PASSWORD


@pytest.fixture
def policy(tmp_path):
    path = str(tmp_path / "access_policy.json")
    add_user("alice", TEST_PASSWORD, admin=True, path=path)
    add_user("erin", TEST_PASSWORD, path=path, actor="alice")
    return path


def test_an_employee_asks_and_an_admin_also_reviews(policy):
    def held(user):
        return {p for p in ("query", "review", "auto_approve") if authorize(user, "default", p, path=policy)}

    assert held("erin") == {"query", "auto_approve"}
    assert held("alice") == {"query", "review", "auto_approve"}
    assert held("nobody") == set() and held("") == set()
    assert allowed_workspaces("erin", ["a", "b"], path=policy) == ["a", "b"]
    assert allowed_workspaces("nobody", ["a"], path=policy) == []


def test_what_an_account_reads_follows_its_role(policy):
    assert get_user_clearance("erin", path=policy) == "public"
    assert get_user_clearance("alice", path=policy) == "secret"
    assert get_user_clearance("nobody", path=policy) == "public"


def test_only_an_admin_changes_accounts(policy):
    refused = pytest.raises(PermissionError, match="not an administrator")
    for change in (
        lambda: add_user("frank", TEST_PASSWORD, path=policy, actor="erin"),
        lambda: set_role("erin", "admin", path=policy, actor="erin"),
        lambda: set_password("alice", "another-valid-password-123", path=policy, actor="erin"),
        lambda: revoke_sessions("alice", path=policy, actor="erin"),
        lambda: delete_user("alice", path=policy, actor="erin"),
        lambda: reset_users(path=policy, actor="erin"),
    ):
        with refused:
            change()
    revoke_sessions("erin", path=policy, actor="erin")  # signing yourself out is yours to do
    assert [(u["username"], u["role"]) for u in list_users(path=policy)] == [("alice", "admin"), ("erin", "employee")]


def test_the_last_admin_is_neither_demoted_nor_deleted(policy):
    for change in (lambda: delete_user("alice", path=policy, actor="alice"),
                   lambda: set_role("alice", "employee", path=policy, actor="alice")):
        with pytest.raises(ValueError, match="last administrator"):
            change()
    set_role("erin", "admin", path=policy, actor="alice")
    set_role("alice", "employee", path=policy, actor="erin")
    assert get_user_clearance("alice", path=policy) == "public"


@pytest.mark.parametrize("change", [
    lambda p: set_role("erin", "admin", path=p, actor="alice"),
    lambda p: set_password("erin", "new-strong-password-999", path=p, actor="alice"),
    lambda p: revoke_sessions("erin", path=p, actor="alice"),
    lambda p: delete_user("erin", path=p, actor="alice"),
])
def test_a_change_to_an_account_revokes_its_tokens(policy, change):
    token = issue_token("erin", path=policy)
    assert verify_token(token, path=policy) == "erin"
    change(policy)
    assert verify_token(token, path=policy) == ""


def test_a_recreated_account_does_not_revive_old_tokens(policy):
    token = issue_token("erin", path=policy)
    delete_user("erin", path=policy, actor="alice")
    add_user("erin", TEST_PASSWORD, path=policy, actor="alice")
    assert verify_token(token, path=policy) == ""
    assert verify_token("not.a-token", path=policy) == ""


@pytest.mark.parametrize("version", [1, 2, 3, None])
def test_a_policy_from_an_earlier_version_is_refused_not_converted(tmp_path, version):
    """Converting groups and grants could turn a denial into access."""
    path = tmp_path / "old.json"
    old = {"users": {"alice": {"password_hash": "", "grants": {"default": []}}}, "integrity": "x"}
    if version:
        old["version"] = version
    path.write_text(json.dumps(old))
    with pytest.raises(PolicyIntegrityError, match="another version"):
        load_policy(str(path))
    with pytest.raises(PolicyIntegrityError):
        authorize("alice", "default", "query", path=str(path))
    assert json.loads(path.read_text()) == old, "the old file is left as it was"


def test_a_hand_edited_policy_fails_closed(policy):
    from pathlib import Path

    data = json.loads(Path(policy).read_text())
    data["users"]["erin"]["role"] = "admin"
    Path(policy).write_text(json.dumps(data))
    with pytest.raises(PolicyIntegrityError, match="integrity"):
        authorize("erin", "default", "review", path=policy)


def test_concurrent_account_creation_loses_nothing(policy):
    threads = [threading.Thread(target=add_user, args=(f"user{i}", TEST_PASSWORD), kwargs={"path": policy})
               for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert {f"user{i}" for i in range(6)} <= set(load_policy(policy)["users"])
