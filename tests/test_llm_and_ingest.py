from pathlib import Path
import pytest

from rag_lab.ingestion.ingest import ingest_workspace
from rag_lab.config import settings


def test_idempotent_ingestion_manifest(tmp_path: Path, monkeypatch):
    source_dir = tmp_path / "source" / "everyone"
    source_dir.mkdir(parents=True)
    doc = source_dir / "test.txt"
    doc.write_text("Company expense policy states all receipts must be submitted within 30 days.")

    # Redirect storage dirs to tmp_path
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    monkeypatch.setattr(settings, "knowledge_base_dir", str(tmp_path / "knowledge_base"))

    # First ingestion
    res1 = ingest_workspace("test_idempotent", str(source_dir.parent))
    assert res1.ok is True
    assert res1.unchanged is False
    assert res1.chunks >= 1

    # Second ingestion: identical source directory
    res2 = ingest_workspace("test_idempotent", str(source_dir.parent))
    assert res2.ok is True
    assert res2.unchanged is True

    # Third ingestion: forced re-index
    res3 = ingest_workspace("test_idempotent", str(source_dir.parent), force=True)
    assert res3.ok is True
    assert res3.unchanged is False


def test_embedding_fingerprint_and_no_silent_model_swap(mocker):
    import rag_lab.retrieval.embedding_provider as embedding_provider
    from rag_lab.retrieval.embedding_provider import EmbeddingUnavailableError, embedding_fingerprint, get_embedding_model

    assert embedding_fingerprint("fastembed").startswith("fastembed:")

    # A FastEmbed failure surfaces as an actionable error; it never swaps in a model of another vector size.
    mocker.patch.object(embedding_provider, "LocalFastEmbeddings", side_effect=EmbeddingUnavailableError("run make models"))
    with pytest.raises(EmbeddingUnavailableError):
        get_embedding_model("fastembed")
