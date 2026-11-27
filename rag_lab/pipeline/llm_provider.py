"""LLM factory: Ollama, with an in-process extractive synthesizer as the labelled fallback.

Ensures the Local RAG Lab operates seamlessly:
- Uses local Ollama (default `qwen3:8b`, settings.chat_model) when the daemon is active.
- Gracefully falls back to an in-process grounded context synthesizer when no external daemon is running.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from rag_lab.config import settings
from rag_lab.pipeline.text import split_prose
from rag_lab.lang import STOPWORDS, abstain_reply, detect_language, same_word as _same_word, words

# Words the extractive synthesizer ignores when matching a question to context sentences.
_EXTRACTOR_IGNORE = STOPWORDS | {"is", "our", "the", "are", "for", "to", "in", "a", "an", "of", "and"}

logger = logging.getLogger("llm_provider")


_TABLE_ROW = re.compile(r"\S \| \S")


def _units(chunk: str) -> list[str]:
    """Quotable units of one chunk: each table row (`A: x | B: y`) on its own, prose lines joined into one run.

    A table has no full stops, so splitting only at sentence ends would quote the whole table for one cell.
    """
    units: list[str] = []
    prose: list[str] = []
    for line in chunk.splitlines():
        if _TABLE_ROW.search(line):
            if prose:
                units.append(" ".join(" ".join(prose).split()))
                prose = []
            units.append(" ".join(line.split()))
        elif line.strip():
            prose.append(line.strip())
    if prose:
        units.append(" ".join(" ".join(prose).split()))
    return units


class DeterministicContextLLM(BaseChatModel):
    """In-process, zero-dependency synthesizer that extracts and constructs answers

    directly from provided context chunks. Used for air-gapped demo runs, testing,
    and automatic fallback when local inference daemons are unreachable.
    """

    model_name: str = "deterministic-context-synthesizer"

    def _extract_answer(self, prompt: str) -> str:
        # Prompt structure expected:
        # Context:\n{context}\n\nQuestion: {q}\n\nAnswer concisely based strictly on the context:
        context = ""
        question = ""

        if "Context:" in prompt and "\n\nQuestion:" in prompt:
            ctx_part, q_part = prompt.rsplit("\n\nQuestion:", 1)
            if ctx_part.startswith("Context:"):
                ctx_part = ctx_part[len("Context:"):].strip()
            else:
                ctx_part = ctx_part.replace("Context:", "", 1).strip()
            # Remove document tags and separators; only document sentences may be quoted. A chunk's markdown
            # headings are not quoted either, but they count when ranking its sentences (see below): a sentence
            # such as "The hotel cap is 124 EUR" belongs to the region named in its heading.
            ctx_part = re.sub(r"</?documents?\b[^>]*>", "\n", ctx_part)
            chunks = [c.strip() for c in re.split(r"\n\s*---\s*\n|\n{2,}", ctx_part) if c.strip()]
            bodies: list[str] = []
            units: list[tuple[str, set[str]]] = []
            for chunk in chunks:
                lines = chunk.splitlines()
                heading_words = set(words(" ".join(ln for ln in lines if ln.lstrip().startswith("#"))))
                body = "\n".join(ln for ln in lines if not ln.lstrip().startswith("#"))
                bodies.append(body)
                units += [(unit, heading_words) for unit in _units(body)]
            context = " ".join(" ".join(b.split()) for b in bodies if b.strip())

            if "\n\nAnswer" in q_part:
                question = q_part.rsplit("\n\nAnswer", 1)[0].strip()
            elif "Answer" in q_part:
                question = q_part.rsplit("Answer", 1)[0].strip()
            else:
                question = q_part.strip()
        else:
            context = prompt
            units = [(context, set())]
            question = ""

        if not context:
            return abstain_reply(detect_language(question))

        # Find the most relevant sentences in context matching question tokens
        q_tokens = set(words(question)) - _EXTRACTOR_IGNORE
        sentences = [(s, heading_words) for unit, heading_words in units for s in (
            [unit] if _TABLE_ROW.search(unit) else split_prose(unit))]

        matched_sentences = []
        for s, heading_words in sentences:
            s_clean = s.strip()
            if not s_clean:
                continue
            s_tokens = set(words(s_clean))
            overlap = sum(1 for q in q_tokens if any(_same_word(q, t) for t in s_tokens))
            if overlap > 0:
                # The chunk's headings break ties between sentences that read alike (same limit, other region).
                overlap += sum(1 for q in q_tokens if any(_same_word(q, t) for t in heading_words))
                matched_sentences.append((overlap, s_clean))

        if matched_sentences:
            # Keep only the sentences tied for the strongest overlap, so a weak second match cannot pad the answer.
            top_overlap = max(overlap for overlap, _ in matched_sentences)
            best_sentences = [text for overlap, text in matched_sentences if overlap == top_overlap][:2]
            return " ".join(best_sentences)

        # Fallback to the first sentence of context
        first_sentence = sentences[0][0].strip() if sentences else context[:200]
        return f"Based on available documentation: {first_sentence}"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = messages[-1].content if messages else ""
        if isinstance(prompt_text, list):
            prompt_text = " ".join(str(p) for p in prompt_text)

        answer = self._extract_answer(str(prompt_text))
        gen = ChatGeneration(message=AIMessage(content=answer))
        return ChatResult(generations=[gen])

    @property
    def _llm_type(self) -> str:
        return "deterministic-context-synthesizer"


def is_ollama_alive(base_url: str | None = None, timeout_sec: float = 0.5) -> bool:
    """Fast check whether local Ollama server is responding."""
    base_url = settings.ollama_base_url if base_url is None else base_url
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        resp = httpx.get(url, timeout=timeout_sec)
        return resp.status_code == 200
    except Exception:
        return False


def ollama_models(base_url: str | None = None, timeout_sec: float = 0.5) -> set[str] | None:
    """Names of the models pulled into the local Ollama server, or None when it is unreachable.

    Names are returned both as listed ("nomic-embed-text:latest") and without a ":latest" tag, so a
    configured name matches either way.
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


def _ollama_chat() -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.chat_model,
        base_url=settings.ollama_base_url,
        temperature=0.0,
        # Reasoning models answer directly: a thinking pass multiplies latency for short policy answers, and
        # its text must never reach the graders. Models without a thinking mode ignore the flag.
        reasoning=False,
        client_kwargs={"timeout": settings.ollama_timeout_sec},
    )


PROVIDERS = ("auto", "ollama", "deterministic")


def llm_is_fallback(llm: BaseChatModel, provider: str | None = None) -> bool:
    """True when `llm` is the in-process extractive synthesizer and nobody asked for it.

    Choosing LLM_PROVIDER=deterministic is a deliberate setting. Landing on it because the model
    server is unreachable is a degradation that the reviewer and the user must be told about.
    """
    active = (provider or settings.llm_provider).lower().strip()
    return isinstance(llm, DeterministicContextLLM) and active != "deterministic"


def get_chat_llm(provider: str | None = None) -> BaseChatModel:
    """Factory returning the appropriate chat model based on environment and runtime availability."""
    active = (provider or settings.llm_provider).lower().strip()

    if active not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {', '.join(PROVIDERS)}; got '{active}'.")

    if active == "deterministic":
        return DeterministicContextLLM()

    if active == "ollama":
        return _ollama_chat()

    # "auto" mode: probe Ollama; if running, use it; otherwise fallback to DeterministicContextLLM
    if is_ollama_alive(settings.ollama_base_url):
        try:
            return _ollama_chat()
        except Exception as exc:
            logger.warning("Could not initialize ChatOllama: %s. Using in-process synthesizer.", exc)

    logger.info("Ollama is offline or unreachable; using in-process context synthesizer.")
    return DeterministicContextLLM()
