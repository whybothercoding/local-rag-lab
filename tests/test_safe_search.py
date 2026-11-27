from pathlib import Path

from rag_lab.config import settings
from rag_lab.retrieval.embedding_provider import LocalFastEmbeddings, get_embedding_model
from rag_lab.retrieval.sparse_search import search_sparse_chunks
from conftest import publish_chunks


def test_in_process_fast_embeddings():
    embedder = LocalFastEmbeddings()
    vector = embedder.embed_query("Security and compliance policy")
    assert isinstance(vector, list)
    assert len(vector) > 0
    assert isinstance(vector[0], float)

    docs = ["First document text", "Second document text"]
    doc_vectors = embedder.embed_documents(docs)
    assert len(doc_vectors) == 2
    assert len(doc_vectors[0]) == len(vector)


def test_embedding_factory_default():
    embedder = get_embedding_model()
    assert isinstance(embedder, LocalFastEmbeddings)


def test_keyword_search_ranks_by_words_and_cites_the_source(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    publish_chunks("ws", ["c1", "c2", "c3"], ["sla.md", "deploy.md", "hr.txt"], [
        "Company rollback SLA is strictly under 5 minutes.",
        "Production deployments occur on Tuesday evenings.",
        "Annual leave request requires manager signoff.",
    ])
    results = search_sparse_chunks("ws", "What is the rollback SLA?", top_n=2)
    assert results[0]["id"] == "c1" and "strictly under 5 minutes" in results[0]["content"]
    assert results[0]["citation"] == "[c1] sla.md"


def test_keyword_search_matches_english_inflections_and_ignores_accents(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    publish_chunks("ws", ["a", "b"], ["a.md", "b.md"], ["Deployments run on Tuesday.", "The café opens at nine."])
    assert [r["id"] for r in search_sparse_chunks("ws", "deployment")] == ["a"]
    assert [r["id"] for r in search_sparse_chunks("ws", "cafe opening")] == ["b"]
    assert search_sparse_chunks("ws", "a ?") == []


def test_query_syntax_in_a_question_is_just_words(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    publish_chunks("ws", ["a"], ["a.md"], ["Rollback SLA."])
    for query in ('rollback" OR "', "rollback NOT sla", "col:rollback*", "(rollback)"):
        assert [r["id"] for r in search_sparse_chunks("ws", query)] == ["a"], query
