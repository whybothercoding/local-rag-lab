"""Tests for Zero Trust Document-Level Role-Based Access Control (RBAC).

Verifies:
1. Clearance taxonomy (public, secret) and hierarchical inheritance.
2. The folder a file is in decides its clearance (tests/test_discovery.py).
3. Clearance filtering in vector and keyword search.
4. Total retrieval isolation: users with lower clearance cannot retrieve or view chunks
   from higher clearance documents even with exact keyword matches.
"""
from pathlib import Path

from rag_lab.security.access import (
    CLEARANCE_LEVELS,
    DEFAULT_CLEARANCE,
    FOLDER_CLEARANCE,
    add_user,
    allowed_clearances,
    issue_token,
)
from rag_lab.ingestion.ingest import ingest_workspace
from rag_lab.retrieval.sparse_search import search_sparse_chunks
from conftest import publish_chunks
from rag_lab.pipeline.retrieval import hybrid_retrieval_node
from rag_lab.config import settings


def test_there_are_two_levels_and_the_folder_names_them():
    assert DEFAULT_CLEARANCE == "public"
    assert CLEARANCE_LEVELS == ("public", "secret")
    assert FOLDER_CLEARANCE == {"everyone": "public", "admins": "secret"}
    assert allowed_clearances("public") == ["public"]
    assert allowed_clearances("secret") == ["public", "secret"]
    # Unknown or invalid falls back to public
    assert allowed_clearances("invalid_role") == ["public"]
    assert allowed_clearances("") == ["public"]


def test_sparse_search_clearance_filtering(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    publish_chunks("ws", ["c1", "c2"], ["handbook.md", "keys.md"],
                   ["Project roadmap and public guidelines for everyone", "Top secret database master encryption passphrase"],
                   ["public", "secret"])

    assert search_sparse_chunks("ws", "database passphrase", allowed_clearances=["public"]) == []
    assert [r["id"] for r in search_sparse_chunks("ws", "database passphrase", allowed_clearances=["public", "secret"])] == ["c2"]
    # An empty list fails closed
    assert search_sparse_chunks("ws", "database passphrase", allowed_clearances=[]) == []


def test_hybrid_retrieval_clearance_enforcement(tmp_path: Path, monkeypatch):
    """Integration test verifying end-to-end clearance filtering in hybrid_retrieval_node."""
    ws_id = "rbac_test"
    source_dir = tmp_path / "source"
    (source_dir / "everyone").mkdir(parents=True)
    (source_dir / "admins").mkdir()

    # Public document
    (source_dir / "everyone" / "public.md").write_text("General company info and public holiday calendar.")
    # Secret document
    (source_dir / "admins" / "secret.md").write_text("Project Quantum master encryption secret key is XYZ-999.")

    policy_path = str(tmp_path / "access_policy.json")

    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(settings, "access_policy_path", policy_path)
    monkeypatch.setattr(settings, "access_policy_path", policy_path)

    # Ingest workspace
    res = ingest_workspace(ws_id, str(source_dir), force=True)
    assert res.ok

    # Setup two users: Bob (public) and Alice (secret)
    add_user("bob", "Password123!@#", path=policy_path)  # an employee: public documents only
    bob_token = issue_token("bob")

    add_user("alice", "Password123!@#", admin=True, path=policy_path)
    alice_token = issue_token("alice")

    # Bob asks for the secret key
    bob_state = {
        "workspace_id": ws_id,
        "principal": "bob",
        "principal_token": bob_token,
        "sanitized_question": "What is the Project Quantum master encryption secret key?",
    }
    bob_out = hybrid_retrieval_node(bob_state)
    # Bob must NOT receive the secret document chunks
    for doc in bob_out.get("documents", []):
        assert "XYZ-999" not in doc

    # Alice asks for the secret key
    alice_state = {
        "workspace_id": ws_id,
        "principal": "alice",
        "principal_token": alice_token,
        "sanitized_question": "What is the Project Quantum master encryption secret key?",
    }
    alice_out = hybrid_retrieval_node(alice_state)
    # Alice has secret clearance and should receive the relevant chunk
    found_secret = any("XYZ-999" in doc for doc in alice_out.get("documents", []))
    assert found_secret is True
