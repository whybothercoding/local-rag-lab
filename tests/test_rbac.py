"""Tests for Zero Trust Document-Level Role-Based Access Control (RBAC).

Verifies:
1. Clearance taxonomy (public, internal, confidential, secret) and hierarchical inheritance.
2. Document frontmatter / header parsing during ingestion.
3. Clearance filtering in vector and keyword search.
4. Total retrieval isolation: users with lower clearance cannot retrieve or view chunks
   from higher clearance documents even with exact keyword matches.
"""
from pathlib import Path
import pytest

from rag_lab.security.access import (
    CLEARANCE_LEVELS,
    DEFAULT_CLEARANCE,
    add_user,
    allowed_clearances,
    issue_token,
)
from rag_lab.ingestion.ingest import _extract_doc_clearance, ingest_workspace
from rag_lab.retrieval.sparse_search import search_sparse_chunks
from conftest import publish_chunks
from rag_lab.pipeline.retrieval import hybrid_retrieval_node
from rag_lab.config import settings


def test_clearance_taxonomy_and_hierarchy():
    assert DEFAULT_CLEARANCE == "public"
    assert CLEARANCE_LEVELS == ("public", "internal", "confidential", "secret")

    assert allowed_clearances("public") == ["public"]
    assert allowed_clearances("internal") == ["public", "internal"]
    assert allowed_clearances("confidential") == ["public", "internal", "confidential"]
    assert allowed_clearances("secret") == ["public", "internal", "confidential", "secret"]

    # Unknown or invalid fallback to public
    assert allowed_clearances("invalid_role") == ["public"]
    assert allowed_clearances("") == ["public"]


def test_extract_doc_clearance():
    # YAML frontmatter
    doc1 = "---\nclearance: confidential\ntitle: Internal memo\n---\nConfidential financial report content."
    clr1, body1 = _extract_doc_clearance(doc1)
    assert clr1 == "confidential"
    assert body1 == "Confidential financial report content."

    # Markdown header
    doc2 = "# clearance: secret\nSecret server deployment keys."
    clr2, body2 = _extract_doc_clearance(doc2)
    assert clr2 == "secret"
    assert body2 == "Secret server deployment keys."

    # Bracket header
    doc3 = "[clearance]: internal\nInternal guidelines."
    clr3, body3 = _extract_doc_clearance(doc3)
    assert clr3 == "internal"
    assert body3 == "Internal guidelines."

    # Default / unlabelled document
    doc4 = "Regular public documentation text."
    clr4, body4 = _extract_doc_clearance(doc4)
    assert clr4 == "public"
    assert body4 == "Regular public documentation text."

    # Invalid explicit clearance fails closed instead of silently downgrading to public
    with pytest.raises(ValueError, match="invalid clearance"):
        _extract_doc_clearance("---\nclearance: top_secret\n---\nClassified content.")
    with pytest.raises(ValueError, match="invalid clearance"):
        _extract_doc_clearance("# clearance: restricted\nClassified content.")


def test_sparse_search_clearance_filtering(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    ws_id = "test_clearance_ws"

    chunk_ids = ["c1", "c2", "c3"]
    sources = ["handbook.md", "finances.md", "keys.md"]
    chunks = [
        "Project roadmap and public guidelines for everyone",
        "Confidential quarterly profits and executive compensation",
        "Top secret database master encryption passphrase",
    ]
    clearances = ["public", "confidential", "secret"]

    publish_chunks(ws_id, chunk_ids, sources, chunks, clearances)

    # 1. Public user query
    pub_res = search_sparse_chunks(
        workspace_id=ws_id,
        query="database passphrase",
        allowed_clearances=["public"],
    )
    # The secret chunk matches the query words, but user only has public clearance!
    assert len(pub_res) == 0

    # 2. Confidential user query
    conf_res = search_sparse_chunks(
        workspace_id=ws_id,
        query="compensation profits",
        allowed_clearances=["public", "internal", "confidential"],
    )
    assert len(conf_res) == 1
    assert conf_res[0]["id"] == "c2"

    # Confidential user still cannot see secret
    conf_secret = search_sparse_chunks(
        workspace_id=ws_id,
        query="database passphrase",
        allowed_clearances=["public", "internal", "confidential"],
    )
    assert len(conf_secret) == 0

    # 3. Secret user query
    sec_res = search_sparse_chunks(
        workspace_id=ws_id,
        query="database passphrase",
        allowed_clearances=["public", "internal", "confidential", "secret"],
    )
    assert len(sec_res) == 1
    assert sec_res[0]["id"] == "c3"

    # 4. Empty allowed_clearances fails closed and returns no results
    empty_res = search_sparse_chunks(
        workspace_id=ws_id,
        query="database passphrase",
        allowed_clearances=[],
    )
    assert empty_res == []


def test_hybrid_retrieval_clearance_enforcement(tmp_path: Path, monkeypatch):
    """Integration test verifying end-to-end clearance filtering in hybrid_retrieval_node."""
    ws_id = "rbac_test"
    source_dir = tmp_path / "source"
    source_dir.mkdir()

    # Public document
    (source_dir / "public.md").write_text("General company info and public holiday calendar.")
    # Secret document
    (source_dir / "secret.md").write_text(
        "---\nclearance: secret\n---\nProject Quantum master encryption secret key is XYZ-999."
    )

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
