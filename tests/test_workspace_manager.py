from pathlib import Path

import pytest

from rag_lab.config import settings
from rag_lab.storage.workspace_manager import get_stats, sanitize_workspace_id


@pytest.fixture(autouse=True)
def isolated_knowledge_base(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "knowledge_base_dir", str(tmp_path / "knowledge_base"))


def test_sanitize_workspace_id():
    assert sanitize_workspace_id("Accounting & Finance") == "accounting_finance"
    assert sanitize_workspace_id("Workspace---2026!!!") == "workspace_2026"
    assert sanitize_workspace_id("   legal   ") == "legal"
    assert sanitize_workspace_id("___") == ""


def test_stats_of_an_empty_knowledge_base(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "index_path", str(tmp_path / "index.db"))
    assert get_stats() == {"files": 0, "chunks": 0, "embedding": None}


# --- make status: provider-aware readiness ---------------------------------------

def _status(capsys, monkeypatch, *, embedding="fastembed", pulled="ready"):
    from rag_lab.storage.workspace_manager import print_status

    monkeypatch.setattr("rag_lab.storage.workspace_manager.KNOWLEDGE_BASE", "default")
    monkeypatch.setattr(settings, "embedding_provider", embedding)
    models = {settings.chat_model} if pulled == "ready" else pulled
    monkeypatch.setattr("rag_lab.pipeline.ollama.ollama_models", lambda *a, **k: models)
    code = print_status()
    return code, capsys.readouterr().out


def test_status_default_configuration_is_healthy_with_the_model_pulled(rollback_index, capsys, monkeypatch):
    code, out = _status(capsys, monkeypatch)
    assert code == 0, out
    assert "Embedding provider  : fastembed:" in out and "[OK] Ollama" in out
    assert "indexed with" not in out


def test_status_flags_an_offline_server_and_a_missing_model(rollback_index, capsys, monkeypatch):
    from rag_lab.config import settings

    code, out = _status(capsys, monkeypatch, pulled=None)
    assert code == 1 and "no question can be answered" in out
    code, out = _status(capsys, monkeypatch, pulled=set())
    assert code == 1 and f"{settings.chat_model} is not pulled" in out


def test_status_reports_an_index_built_with_another_model(rollback_index, capsys, monkeypatch):
    """An index built before the Ollama embedding path was removed carries an ollama: fingerprint."""
    monkeypatch.setattr("rag_lab.retrieval.embedding_provider.embedding_fingerprint", lambda *a, **k: "fastembed:other/model")
    code, out = _status(capsys, monkeypatch)
    assert "Knowledge base      : indexed with fastembed:" in out
    assert "make sync ADMIN=<admin> FORCE=1" in out


def test_status_names_the_way_out_of_a_leftover_ollama_embedding_setting(rollback_index, capsys, monkeypatch):
    code, out = _status(capsys, monkeypatch, embedding="ollama")
    assert code == 1
    assert "no longer supported" in out and "make sync FORCE=1" in out


def test_status_rejects_an_unknown_embedding_provider(rollback_index, capsys, monkeypatch):
    code, out = _status(capsys, monkeypatch, embedding="bogus")
    assert code == 1
    assert "Unknown EMBEDDING_PROVIDER" in out
