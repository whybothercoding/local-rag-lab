"""English word lists and text folding shared by retrieval and routing.

Every comparison runs on folded text: case-folded and stripped of accents, so "Café" matches "cafe".
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

_DATA: dict = json.loads((Path(__file__).resolve().parent / "data" / "en.json").read_text(encoding="utf-8"))
_WORD = re.compile(r"[^\W_]+")


def fold(text: str) -> str:
    """Case-fold and strip accents (NFKD, drop combining marks)."""
    decomposed = unicodedata.normalize("NFKD", (text or "").casefold())
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if not unicodedata.combining(c)))


def words(text: str) -> list[str]:
    """Folded words: letters and digits, never underscores."""
    return _WORD.findall(fold(text))


def _folded_set(key: str) -> frozenset[str]:
    return frozenset(fold(w) for w in _DATA[key])


STOPWORDS: frozenset[str] = _folded_set("stopwords")
NEGATIONS: frozenset[str] = _folded_set("negations")
CHITCHAT_WORDS: frozenset[str] = _folded_set("chitchat_words")
CHITCHAT_PHRASES: tuple[str, ...] = tuple(sorted(" ".join(words(p)) for p in _DATA["chitchat_phrases"]))
CHITCHAT_REPLY: str = str(_DATA["chitchat_reply"])
NUMBER_WORDS: dict[str, str] = {fold(k): v for k, v in _DATA["number_words"].items()}
# "one" is also an article-like word: counting it as a stated "1" would make answers look like they invent a figure.
ARTICLE_NUMBERS: frozenset[str] = _folded_set("article_numbers")
NO_INFO_MARKERS: tuple[str, ...] = tuple(sorted({fold(m) for m in _DATA["no_info_markers"]}))
# What a refusal talks about ("the documents", "the context"), as opposed to a claim about the subject itself.
SOURCE_WORDS: tuple[str, ...] = tuple(sorted(_folded_set("source_words")))
# Longest first, so "ing" is tried before "s".
STEM_SUFFIXES: tuple[str, ...] = tuple(sorted(_folded_set("stem_suffixes"), key=len, reverse=True))


def names_the_sources(sentence: str) -> bool:
    folded = fold(sentence)
    return any(word in folded for word in SOURCE_WORDS)


def is_no_info_sentence(sentence: str) -> bool:
    """True for a sentence that only says the documents lack something ("The documents do not mention the
    dress code."). It makes no claim to check. A sentence that also states a figure is not skipped."""
    folded = fold(sentence)
    return any(marker in folded for marker in NO_INFO_MARKERS) and not re.search(r"\d", sentence)
