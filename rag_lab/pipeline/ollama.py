"""The one model client: the local Ollama server, over HTTP, with fixed sampling and an explicit context size.

There is no fallback. When the server cannot be asked, callers say so: a missing model must never turn into an answer
produced some other way.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from rag_lab.config import settings


class ModelUnavailableError(RuntimeError):
    """The model server could not be asked, or its reply could not be read."""


@dataclass(frozen=True)
class Reply:
    content: str
    prompt_tokens: int


_LOOPBACK = ("localhost", "127.0.0.1", "::1")


def _require_loopback(base_url: str) -> str:
    if urlsplit(base_url).hostname not in _LOOPBACK:
        raise ModelUnavailableError("OLLAMA_BASE_URL is not a loopback address")
    return base_url.rstrip("/")


def local_client(timeout: float, transport: Any = None) -> httpx.Client:
    """The one way to reach the model server. Proxy settings, from the environment or the system, are ignored: they
    would carry questions and documents off this machine."""
    return httpx.Client(timeout=timeout, transport=transport, trust_env=False)


def model_digest(base_url: str, name: str, client: httpx.Client) -> str:
    """The digest of an installed model, or "" when it is not installed."""
    clean_url = _require_loopback(base_url)
    response = client.get(f"{clean_url}/api/tags")
    response.raise_for_status()
    for entry in response.json().get("models", []):
        if entry.get("name") in (name, f"{name}:latest"):
            return str(entry.get("digest", ""))
    return ""


def verify_chat_model(client: httpx.Client) -> None:
    """Refuse a model whose weights are not the pinned ones. Asked every time: a model can be pulled again meanwhile."""
    _require_loopback(settings.ollama_base_url)
    if not settings.chat_model_digest:
        raise ModelUnavailableError(f"no pinned digest for {settings.chat_model}: set OLLAMA_MODEL_DIGEST")
    found = model_digest(settings.ollama_base_url, settings.chat_model, client)
    if found != settings.chat_model_digest:
        raise ModelUnavailableError(f"{settings.chat_model} is {'not installed' if not found else 'not the pinned model'} "
                                    "(run 'make status')")


def ollama_version(base_url: str | None = None, timeout_sec: float = 0.5) -> str | None:
    try:
        clean_url = _require_loopback(base_url or settings.ollama_base_url)
        with local_client(timeout_sec) as client:
            response = client.get(f"{clean_url}/api/version")
        return str(response.json()["version"])
    except Exception:
        return None


def chat(system: str, user: str, schema: dict[str, Any] | None = None, transport: Any = None) -> Reply:
    """One exchange. With `schema`, the reply is constrained to that JSON shape."""
    payload: dict[str, Any] = {
        "model": settings.chat_model, "stream": False, "think": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": settings.ollama_seed, "num_ctx": settings.ollama_num_ctx},
    }
    if schema is not None:
        payload["format"] = schema
    # Questions and documents go to this machine only.
    clean_url = _require_loopback(settings.ollama_base_url)
    try:
        with local_client(settings.ollama_timeout_sec, transport) as client:
            verify_chat_model(client)
            response = client.post(f"{clean_url}/api/chat", json=payload)
        response.raise_for_status()
        body = response.json()
        content = str(body["message"]["content"])
        return Reply(content, int(body.get("prompt_eval_count") or 0))
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise ModelUnavailableError(f"{type(exc).__name__}: {exc}") from exc


def ollama_models(base_url: str | None = None, timeout_sec: float = 0.5) -> set[str] | None:
    """Names of the models pulled into the local server, or None when it is unreachable.

    Names are returned both as listed ("name:latest") and without the ":latest" tag, so a configured name matches
    either way.
    """
    base_url = settings.ollama_base_url if base_url is None else base_url
    try:
        clean_url = _require_loopback(base_url)
        with local_client(timeout_sec) as client:
            resp = client.get(f"{clean_url}/api/tags")
        if resp.status_code != 200:
            return None
        names: set[str] = set()
        for entry in resp.json().get("models", []):
            name = str(entry.get("name") or entry.get("model") or "")
            if name:
                names.add(name)
                if name.endswith(":latest"):
                    names.add(name[: -len(":latest")])
        return names
    except Exception:
        return None


def main() -> int:
    """Fetch the chat model only when it is not installed, then say whether it is the pinned one.

    Never pull over an installed model: the registry tag may have moved, and the measured weights would be replaced.
    """
    try:
        _require_loopback(settings.ollama_base_url)
        with local_client(5) as client:
            if not model_digest(settings.ollama_base_url, settings.chat_model, client):
                subprocess.run(["ollama", "pull", settings.chat_model], check=True)
            if not settings.chat_model_digest:
                found = model_digest(settings.ollama_base_url, settings.chat_model, client)
                if found:
                    print("To use this model, put these lines in .env (README, A different model):\n"
                          f"OLLAMA_MODEL={settings.chat_model}\nOLLAMA_MODEL_DIGEST={found}")
                    return 1
            verify_chat_model(client)
    except (ModelUnavailableError, httpx.HTTPError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"Chat model check failed: {exc}")
        return 1
    print(f"{settings.chat_model} matches its pinned digest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
