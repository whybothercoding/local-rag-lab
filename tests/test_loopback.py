"""Questions and documents reach the model server directly: no proxy setting may route them elsewhere."""
import re

from rag_lab.config import ROOT
from rag_lab.pipeline import ollama


def test_the_model_client_ignores_proxy_settings(monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://proxy.example.com:3128")
        monkeypatch.setenv(name.lower(), "http://proxy.example.com:3128")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    with ollama.local_client(1) as client:
        assert not client._mounts, "a proxy was picked up from the environment"


def test_every_http_call_goes_through_that_client():
    calls = re.compile(r"httpx\.(?:Client|AsyncClient|get|post|request|stream)\(")
    found = [(path.name, len(calls.findall(path.read_text(encoding="utf-8")))) for path in (ROOT / "rag_lab").rglob("*.py")]
    assert [item for item in found if item[1]] == [("ollama.py", 1)]


def test_all_ollama_helpers_refuse_non_loopback_urls(monkeypatch):
    import pytest
    from rag_lab.config import settings
    from rag_lab.pipeline import ollama

    monkeypatch.setattr(settings, "ollama_base_url", "https://example.com:11434")
    with pytest.raises(ollama.ModelUnavailableError, match="loopback"):
        ollama._require_loopback("https://example.com:11434")
    with ollama.local_client(0.5) as client:
        with pytest.raises(ollama.ModelUnavailableError, match="loopback"):
            ollama.model_digest("https://example.com:11434", "qwen3:8b", client)
    assert ollama.main() == 1
