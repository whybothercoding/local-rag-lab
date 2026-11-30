"""The index's contract: ranking and similarity, the clearance guard, and one all-or-nothing publish."""
import sqlite3
import stat
from pathlib import Path

import numpy as np
import pytest

from rag_lab.config import settings
from rag_lab.retrieval.embedding_provider import FINGERPRINT_KEY
from rag_lab.retrieval.sparse_search import search_sparse_chunks
from rag_lab.storage import vector_store as vs
from rag_lab.storage.vector_store import Hit, VectorStoreError, WorkspaceNotIndexed, get_vector_store, guard_hits

DIM = 24
FINGERPRINT = "fastembed:test/model"
CLEARANCES = ["public", "internal", "confidential", "secret"]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    return get_vector_store()


def publish(store, workspace="ops", n=12, seed=1, word="alpha", manifest=None):
    vectors = np.random.default_rng(seed).normal(size=(n, DIM)) * 5.0  # not unit length, like the real embeddings
    ids = [f"{workspace}_{i}" for i in range(n)]
    docs = [f"{word} chunk number{i} of {workspace}" for i in range(n)]
    metas = [{"source": f"doc{i % 3}.md", "workspace": workspace, "clearance": CLEARANCES[i % 4], "id": ids[i]} for i in range(n)]
    store.publish(workspace, ids, docs, metas, vectors.tolist(), FINGERPRINT, manifest)
    return ids, docs, vectors


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))


def test_the_index_is_one_owner_only_file(store):
    publish(store)
    assert stat.S_IMODE(Path(settings.index_path).stat().st_mode) == 0o600


def test_an_unindexed_workspace_is_reported_not_guessed(store):
    assert not store.exists("ghost") and "ghost" not in store.workspaces()
    for call in (lambda: store.count("ghost"), lambda: store.collection_metadata("ghost"),
                 lambda: store.query("ghost", [0.1] * DIM, 3, CLEARANCES)):
        with pytest.raises(WorkspaceNotIndexed):
            call()
    assert search_sparse_chunks("ghost", "anything", allowed_clearances=CLEARANCES) == []


def test_similarity_is_cosine_ranked_best_first(store):
    ids, _, vectors = publish(store)
    question = np.random.default_rng(9).normal(size=DIM)
    hits = store.query("ops", question.tolist(), 5, CLEARANCES)
    expected = sorted(((cosine(question, v), i) for i, v in zip(ids, vectors)), reverse=True)[:5]
    assert [h.id for h in hits] == [i for _, i in expected]
    assert [h.similarity for h in hits] == pytest.approx([s for s, _ in expected], abs=1e-5)
    assert store.collection_metadata("ops") == {FINGERPRINT_KEY: FINGERPRINT}


def test_the_callers_clearance_limits_both_searches(store):
    publish(store)
    for allowed in (["public"], ["public", "internal"]):
        dense = store.query("ops", [1.0] * DIM, 20, allowed)
        words = search_sparse_chunks("ops", "alpha chunk", top_n=20, allowed_clearances=allowed)
        assert {h.metadata["clearance"] for h in dense} == set(allowed) == {w["clearance"] for w in words}
        assert {h.id for h in dense} == {w["id"] for w in words}
    assert store.query("ops", [1.0] * DIM, 5, []) == [] and search_sparse_chunks("ops", "alpha", allowed_clearances=[]) == []
    assert {w["clearance"] for w in search_sparse_chunks("ops", "alpha", top_n=20)} == {"public"}, "no list means public"


def test_a_workspace_never_returns_another_workspaces_chunks(store):
    publish(store, "ops", word="alpha")
    publish(store, "hr", word="alpha")
    assert all(h.id.startswith("ops_") for h in store.query("ops", [1.0] * DIM, 30, CLEARANCES))
    assert all(w["id"].startswith("hr_") for w in search_sparse_chunks("hr", "alpha", top_n=30, allowed_clearances=CLEARANCES))


def test_publish_replaces_the_whole_workspace_and_records_its_manifest(store):
    publish(store, n=12, word="alpha", manifest={"files": {"a": "1"}})
    assert store.query("ops", [1.0] * DIM, 3, CLEARANCES)  # fills the vector cache
    publish(store, n=4, seed=2, word="bravo", manifest={"files": {"b": "2"}})
    assert store.count("ops") == 4 and store.manifest("ops") == {"files": {"b": "2"}}
    assert search_sparse_chunks("ops", "alpha", allowed_clearances=CLEARANCES) == []
    assert all(h.document.startswith("bravo") for h in store.query("ops", [1.0] * DIM, 10, CLEARANCES))


@pytest.mark.parametrize("table", ["chunks", "chunk_words", "workspaces"])
def test_a_publish_that_fails_part_way_leaves_the_old_index_serving(store, monkeypatch, table):
    """The old flaw: vectors were replaced first, so a failed keyword write left old access levels searchable."""
    publish(store, word="alpha", manifest={"files": {"a": "1"}})
    real = vs.connect

    def breaking():
        conn = real()
        conn.set_authorizer(lambda action, arg1, *_: sqlite3.SQLITE_DENY
                            if action == sqlite3.SQLITE_INSERT and str(arg1).startswith(table) else sqlite3.SQLITE_OK)
        return conn

    monkeypatch.setattr(vs, "connect", breaking)
    with pytest.raises(sqlite3.DatabaseError):
        publish(store, n=3, word="bravo", manifest={"files": {"b": "2"}})
    monkeypatch.setattr(vs, "connect", real)
    assert store.count("ops") == 12 and store.manifest("ops") == {"files": {"a": "1"}}
    assert len(search_sparse_chunks("ops", "alpha", top_n=20, allowed_clearances=CLEARANCES)) == 12
    assert search_sparse_chunks("ops", "bravo", allowed_clearances=CLEARANCES) == []


def test_lists_of_different_length_are_refused_before_anything_is_written(store):
    publish(store)
    with pytest.raises(ValueError, match="differ in length"):
        store.publish("ops", ["a", "b"], ["one"], [{}], [[0.0]], FINGERPRINT)
    assert store.count("ops") == 12


def test_a_question_from_another_model_is_refused_not_compared(store):
    publish(store)
    with pytest.raises(VectorStoreError, match="re-index"):
        store.query("ops", [1.0] * (DIM + 1), 3, CLEARANCES)


def test_read_vectors_returns_each_chunk_text_with_its_vector(store):
    _, docs, vectors = publish(store)
    found = dict(store.read_vectors("ops"))
    assert set(found) == set(docs)
    assert all(cosine(found[d], v) == pytest.approx(1.0, abs=1e-5) for d, v in zip(docs, vectors))


def test_delete_removes_text_keywords_and_manifest_and_is_quiet_when_there_is_none(store):
    publish(store, manifest={"files": {}})
    store.delete("ops")
    store.delete("never_there")
    assert not store.exists("ops") and store.manifest("ops") is None
    assert search_sparse_chunks("ops", "alpha", allowed_clearances=CLEARANCES) == []


def test_delete_and_republish_never_serves_stale_cached_vectors(store):
    publish(store, n=4, seed=1, word="alpha")
    assert all(h.document.startswith("alpha") for h in store.query("ops", [1.0] * DIM, 10, CLEARANCES))

    store.delete("ops")
    publish(store, n=4, seed=2, word="bravo")
    assert all(h.document.startswith("bravo") for h in store.query("ops", [1.0] * DIM, 10, CLEARANCES))

    # Simulate another process deleting and republishing without touching this process's _MATRICES cache.
    with vs.connect() as conn:
        conn.execute("DELETE FROM workspaces WHERE workspace = 'ops'")
    publish(store, n=4, seed=3, word="charlie")
    assert all(h.document.startswith("charlie") for h in store.query("ops", [1.0] * DIM, 10, CLEARANCES))


def test_the_guard_drops_untagged_foreign_and_uncleared_hits():
    def hit(cid, clearance, workspace="ops"):
        meta = {"workspace": workspace, **({} if clearance is None else {"clearance": clearance})}
        return Hit(cid, "text", meta, 0.9)

    hits = [hit("pub", "public"), hit("sec", "secret"), hit("none", None), hit("blank", ""), hit("junk", "top-secret"),
            hit("other", "public", "hr"), hit("upper", "PUBLIC")]
    assert [h.id for h in guard_hits(hits, "ops", ["public"])] == ["pub", "upper"]
    assert guard_hits(hits, "ops", []) == []


def test_a_chunk_without_a_clearance_is_never_found(store):
    store.publish("ops", ["x"], ["alpha untagged"], [{"source": "x.md", "workspace": "ops"}], [[1.0] * DIM], FINGERPRINT)
    assert store.query("ops", [1.0] * DIM, 3, CLEARANCES) == []
    assert search_sparse_chunks("ops", "alpha", allowed_clearances=CLEARANCES) == []
