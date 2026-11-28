"""Embedding provider contract: no silent model switch, fingerprinted indexes, and a labelled mismatch."""
import pytest

import rag_lab.retrieval.embedding_provider as embedding_provider
from rag_lab.pipeline.generation import generate_node
from rag_lab.pipeline.state import BLOCKING_DEGRADED_PREFIXES, SERVICE_UNAVAILABLE_MESSAGE
from rag_lab.pipeline.retrieval import _embedding_mismatch, hybrid_retrieval_node
from rag_lab.config import settings
from rag_lab.storage.vector_store import get_vector_store
from rag_lab.retrieval.embedding_provider import (
    FINGERPRINT_KEY,
    EmbeddingUnavailableError,
    LocalFastEmbeddings,
    embedding_fingerprint,
    get_embedding_model,
    stored_fingerprint,
)

QUESTION = "What is the rollback SLA?"
# What an index built before the Ollama embedding path was removed carries: a model this runtime no longer has.
OLLAMA_FINGERPRINT = "ollama:nomic-embed-text"
FASTEMBED_FINGERPRINT = f"fastembed:{settings.fastembed_model}"


def _retrieval_state(question: str = QUESTION) -> dict:
    return {"sanitized_question": question, "workspace_id": "default", "telemetry": {}, "degraded": []}


# --- provider selection ---------------------------------------------------------

def test_fingerprints_name_the_provider_and_model():
    assert embedding_fingerprint("fastembed") == FASTEMBED_FINGERPRINT
    assert embedding_fingerprint(" FastEmbed ") == FASTEMBED_FINGERPRINT


def test_fastembed_is_the_only_provider():
    assert isinstance(get_embedding_model("fastembed"), LocalFastEmbeddings)
    assert isinstance(get_embedding_model(), LocalFastEmbeddings)


def test_the_removed_ollama_provider_fails_loudly_with_the_way_out(monkeypatch):
    """A leftover EMBEDDING_PROVIDER=ollama must not be ignored: that would quietly query an index built by
    another model."""
    for call in (lambda: get_embedding_model("ollama"), lambda: embedding_fingerprint(" Ollama ")):
        with pytest.raises(EmbeddingUnavailableError, match="no longer supported") as caught:
            call()
        assert "make sync FORCE=1" in str(caught.value) and "Unset EMBEDDING_PROVIDER" in str(caught.value)
    monkeypatch.setattr(settings, "embedding_provider", "ollama")
    with pytest.raises(EmbeddingUnavailableError, match="no longer supported"):
        get_embedding_model()


def test_unknown_provider_is_refused_with_the_valid_choices():
    with pytest.raises(EmbeddingUnavailableError, match="Use one of: fastembed"):
        get_embedding_model("openai")
    with pytest.raises(EmbeddingUnavailableError):
        embedding_fingerprint("sentence-transformers")


def test_fastembed_failure_raises_instead_of_switching_to_another_model(tmp_path):
    """A different model would produce vectors of another size: the failure must surface, not switch."""
    broken = LocalFastEmbeddings(cache_dir=str(tmp_path / "no-models-here"))
    with pytest.raises(EmbeddingUnavailableError, match="make models"):
        broken.embed_query("rollback")
    with pytest.raises(EmbeddingUnavailableError):
        broken.embed_documents(["rollback"])


def test_fastembed_load_errors_other_than_integrity_are_wrapped(monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise OSError("disk unreadable")

    monkeypatch.setattr(embedding_provider, "verify_model", boom)
    with pytest.raises(EmbeddingUnavailableError, match="OSError: disk unreadable"):
        LocalFastEmbeddings(cache_dir=str(tmp_path)).embed_query("x")


def test_fastembed_model_is_loaded_once_per_process(monkeypatch):
    get_embedding_model("fastembed").embed_query("warm up")
    calls = []
    monkeypatch.setattr(embedding_provider, "verify_model", lambda *a, **k: calls.append(a))
    get_embedding_model("fastembed").embed_query("first")
    get_embedding_model("fastembed").embed_query("second")
    assert calls == [], "the hash check runs once per process; queries must not repeat it"


# --- stored fingerprints -------------------------------------------------------

def test_stored_fingerprint_prefers_collection_metadata_then_manifest():
    meta = {"hnsw:space": "cosine", FINGERPRINT_KEY: OLLAMA_FINGERPRINT}
    assert stored_fingerprint(meta, {"embedding": FASTEMBED_FINGERPRINT}) == OLLAMA_FINGERPRINT
    # Legacy collection without the key: the manifest has always recorded the model.
    assert stored_fingerprint({"hnsw:space": "cosine"}, {"embedding": FASTEMBED_FINGERPRINT}) == FASTEMBED_FINGERPRINT
    assert stored_fingerprint(None, None) is None
    assert stored_fingerprint({}, {}) is None


def test_ingest_stamps_the_fingerprint_on_the_live_index(rollback_index):
    assert get_vector_store().collection_metadata("default")[FINGERPRINT_KEY] == embedding_fingerprint()


# --- retrieval refuses to compare vectors from two models ----------------------

def test_an_index_built_by_another_model_skips_dense_with_a_labelled_note(rollback_index, monkeypatch):
    monkeypatch.setattr("rag_lab.pipeline.retrieval.embedding_fingerprint", lambda: OLLAMA_FINGERPRINT)

    def must_not_embed(*args, **kwargs):
        raise AssertionError("dense retrieval must not embed a query against a mismatched index")

    monkeypatch.setattr("rag_lab.pipeline.retrieval.get_embedding_model", must_not_embed)
    state = hybrid_retrieval_node(_retrieval_state())

    [note] = state["degraded"]
    assert note.startswith("index_outdated") and "make sync" in note
    assert FASTEMBED_FINGERPRINT in note and OLLAMA_FINGERPRINT in note
    assert state["documents"] == [] and state["citations"] == [], "half a search must not answer"
    answer = generate_node({**_retrieval_state(), **state})
    assert answer["generation"] == SERVICE_UNAVAILABLE_MESSAGE and answer["quotes"] == []
    assert not any(n.startswith(BLOCKING_DEGRADED_PREFIXES) for n in answer["degraded"]), "nothing to review"


def test_matching_fingerprint_queries_dense_normally(rollback_index):
    state = hybrid_retrieval_node(_retrieval_state())
    assert not any(n.startswith("dense_retrieval_unavailable") for n in state["degraded"])
    assert state["telemetry"]["dense_candidates_count"] > 0


def test_legacy_collection_without_metadata_is_checked_against_the_manifest(rollback_index, monkeypatch):
    legacy_meta = {"hnsw:space": "cosine"}
    assert _embedding_mismatch("default", legacy_meta) is None
    monkeypatch.setattr("rag_lab.pipeline.retrieval.embedding_fingerprint", lambda: OLLAMA_FINGERPRINT)
    note = _embedding_mismatch("default", legacy_meta)
    assert note and note.startswith("index_outdated")


def test_index_of_unknown_origin_is_queried(tmp_path, monkeypatch):
    """No metadata and no manifest: nothing to compare, so retrieval proceeds as before."""
    monkeypatch.setattr("rag_lab.pipeline.retrieval.embedding_fingerprint", lambda: OLLAMA_FINGERPRINT)
    assert _embedding_mismatch("default", {"hnsw:space": "l2"}) is None
    (tmp_path / "default_manifest.json").write_text("not json", encoding="utf-8")
    assert _embedding_mismatch("default", None) is None


def test_unloadable_embedding_model_is_reported_with_its_fix(rollback_index, monkeypatch):
    class Broken:
        def embed_query(self, text):
            raise EmbeddingUnavailableError("Embedding model X is not available. Run 'make models'")

    monkeypatch.setattr("rag_lab.pipeline.retrieval.get_embedding_model", lambda: Broken())
    state = hybrid_retrieval_node(_retrieval_state())
    assert any(n.startswith("dense_retrieval_unavailable") and "make models" in n for n in state["degraded"])
    assert state["documents"]


def test_reindexing_after_a_model_change_clears_the_mismatch(rollback_index, monkeypatch):
    """Re-syncing under the new model stores the new fingerprint, so retrieval trusts the index again."""
    from rag_lab.ingestion.ingest import ingest_workspace

    monkeypatch.setattr("rag_lab.ingestion.ingest.embedding_fingerprint", lambda: OLLAMA_FINGERPRINT)
    assert ingest_workspace("default", str(rollback_index.parent), force=True).ok
    monkeypatch.setattr("rag_lab.pipeline.retrieval.embedding_fingerprint", lambda: OLLAMA_FINGERPRINT)
    state = hybrid_retrieval_node(_retrieval_state())
    assert not any(n.startswith("index_outdated") for n in state["degraded"])


# --- Ollama model discovery (used by make status) ------------------------------

def test_sync_with_an_unknown_provider_reports_instead_of_raising(rollback_index, monkeypatch):
    """Even when files are unchanged (the shortcut path), a bad provider is a sync error, not an exception."""
    from rag_lab.ingestion.ingest import ingest_workspace

    monkeypatch.setattr(settings, "embedding_provider", "bogus")
    result = ingest_workspace("default", str(rollback_index.parent))
    assert not result.ok
    assert "Unknown EMBEDDING_PROVIDER" in result.error


def test_a_question_is_embedded_once_and_the_vector_cannot_be_altered_by_a_caller(monkeypatch):
    import numpy as np

    from rag_lab.config import settings
    from rag_lab.retrieval import embedding_provider as ep

    calls: list[str] = []

    class FakeModel:
        def embed(self, texts):
            calls.extend(texts)
            return [np.array([float(len(t)), 1.0]) for t in texts]

    monkeypatch.setattr(ep.LocalFastEmbeddings, "model", property(lambda self: FakeModel()))
    ep._QUERY_VECTORS.clear()
    embedder = ep.LocalFastEmbeddings(model_name="m1")
    first = embedder.embed_query("What is the rollback SLA?")
    first[0] = -1.0  # a caller that edits its copy must not corrupt the remembered vector
    again = embedder.embed_query("What is the rollback SLA?")
    assert len(calls) == 1 and again[0] > 0

    monkeypatch.setattr(settings, "embedding_query_prefix", "query: ")  # another prefix is another vector
    embedder.embed_query("What is the rollback SLA?")
    ep.LocalFastEmbeddings(model_name="m2").embed_query("What is the rollback SLA?")  # and so is another model
    assert len(calls) == 3
    assert calls[1].startswith("query: ")


def test_the_question_vector_memory_is_bounded(monkeypatch):
    import numpy as np

    from rag_lab.retrieval import embedding_provider as ep

    class FakeModel:
        def embed(self, texts):
            return [np.array([1.0]) for _ in texts]

    monkeypatch.setattr(ep.LocalFastEmbeddings, "model", property(lambda self: FakeModel()))
    ep._QUERY_VECTORS.clear()
    embedder = ep.LocalFastEmbeddings(model_name="m1")
    for i in range(ep._QUERY_VECTORS_MAX + 20):
        embedder.embed_query(f"question {i}")
    assert len(ep._QUERY_VECTORS) == ep._QUERY_VECTORS_MAX


def test_the_quantized_embedder_scores_the_same_on_every_processor():
    """The pinned build is quantized: these were measured on Apple silicon, so CI on x86 checks they carry over."""
    model = embedding_provider.get_embedding_model()
    question = model.embed_query("How many days of holiday do I get?")
    passages = model.embed_documents(["Full time staff have 25 days of annual leave each year.",
                                      "Receipts must be filed within 30 days.",
                                      "The shop opens at nine on weekdays."])
    scores = [sum(a * b for a, b in zip(question, p)) / (sum(a * a for a in question) * sum(b * b for b in p)) ** 0.5
              for p in passages]
    assert scores == pytest.approx([0.5579, 0.5378, 0.4357], abs=0.02)
