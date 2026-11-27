"""The one model client: the local Ollama server, over HTTP, with fixed sampling and an explicit context size.

There is no fallback. When the server cannot be asked, callers say so: a missing model must never turn into an answer
produced some other way.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from rag_lab.config import settings


class ModelUnavailableError(RuntimeError):
    """The model server could not be asked, or its reply could not be read."""


@dataclass(frozen=True)
class Reply:
    content: str
    prompt_tokens: int


def chat(system: str, user: str, schema: dict[str, Any] | None = None, transport: Any = None) -> Reply:
    """One exchange. With `schema`, the reply is constrained to that JSON shape."""
    payload: dict[str, Any] = {
        "model": settings.chat_model, "stream": False, "think": False,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {"temperature": 0, "seed": settings.ollama_seed, "num_ctx": settings.ollama_num_ctx},
    }
    if schema is not None:
        payload["format"] = schema
    try:
        with httpx.Client(timeout=settings.ollama_timeout_sec, transport=transport) as client:
            response = client.post(f"{settings.ollama_base_url.rstrip('/')}/api/chat", json=payload)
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
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_sec)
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
