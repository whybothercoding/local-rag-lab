"""Text heuristics: content words, coverage, and sentence splitting.

Everything compares folded words (rag_lab.lang), case- and accent-insensitive.
"""
from __future__ import annotations

import re

from rag_lab.lang import CHITCHAT_PHRASES, CHITCHAT_WORDS, SMALLTALK_WORDS, STOPWORDS, words


def is_chitchat(question: str) -> bool:
    """True when a question is pure greeting/smalltalk with nothing of substance."""
    text = f" {' '.join(words(question))} "
    greeted = False
    for phrase in CHITCHAT_PHRASES:
        greeted = greeted or f" {phrase} " in text
        text = text.replace(f" {phrase} ", " ")
    rest = text.split()
    greeted = greeted or any(w in CHITCHAT_WORDS for w in rest)
    only_filler = all(w in CHITCHAT_WORDS or w in SMALLTALK_WORDS for w in rest)
    return greeted and only_filler


def _keywords(text: str) -> list[str]:
    """Distinct content words in order, dropping filler. Used to turn a question into a search query."""
    seen: dict[str, None] = {}
    for word in words(text):
        if word not in STOPWORDS and (len(word) >= 3 or word.isdigit() or re.fullmatch(r"[^\W\d_]\d+", word)):
            seen.setdefault(word)
    return list(seen)


def _content_terms(text: str) -> set[str]:
    return {word for word in words(text) if len(word) >= 4 and word not in STOPWORDS}


def _coverage(query_terms: set[str], chunk: str) -> float:
    """Share of the query's content words that appear in one chunk."""
    if not query_terms:
        return 0.0
    return len(query_terms & set(words(chunk))) / len(query_terms)


# Sentence ends: . ! ? followed by whitespace. Not after a lone one- or two-digit number ("option 2. Then" stays
# whole); times and decimals ("02:00", "4.5") never meet whitespace.
_SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\b\d\.)(?<!\b\d\d\.)\s+")
# A full stop that does not end a sentence: an initial after a name or another initial ("Nicholas E. Golovin",
# "J. R. R. Tolkien"; a lone capital after a lowercase word, "clades of the Y.", is a sentence end), a title or common
# abbreviation ("St. Johns River", "Dr. Weber"), a dotted one ("e.g.", "U.S.").
# "etc." and "No." can end a sentence, so they are left out; a wrongly joined pair is only a longer sentence,
# while a wrongly cut one quotes half a name.
_ABBREVIATION_END = re.compile(r"(?<![^\W\d_])(?:St|Ste|Dr|Mr|Mrs|Ms|Prof|Jr|Sr|vs|Mt|Ft|ca|cf)\.$")
_INITIAL_END = re.compile(r"(?:^|\b[A-Z]\w*\.? )[A-Z]\.$")
_DOTTED_END = re.compile(r"\b(?:e\.g|i\.e|U\.S|U\.K)\.$")


def _join_abbreviations(parts: list[str]) -> list[str]:
    """Re-join fragments that a full stop cut inside a name or abbreviation."""
    joined: list[str] = []
    for part in parts:
        previous = joined[-1] if joined else ""
        if _DOTTED_END.search(previous) or ((_ABBREVIATION_END.search(previous) or _INITIAL_END.search(previous)) and part[:1].isupper()):
            joined[-1] = f"{previous} {part}"
        else:
            joined.append(part)
    return joined


def split_prose(text: str) -> list[str]:
    """Sentences of one run of prose (no bullets, no line breaks)."""
    return _join_abbreviations([s.strip() for s in _SENTENCE_END.split(text) if s.strip()])
