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
CHITCHAT_WORDS: frozenset[str] = _folded_set("chitchat_words")
CHITCHAT_PHRASES: tuple[str, ...] = tuple(sorted(" ".join(words(p)) for p in _DATA["chitchat_phrases"]))
# Words that may surround a greeting without making it a question. On their own they are not a greeting.
SMALLTALK_WORDS: frozenset[str] = _folded_set("smalltalk_words")
CHITCHAT_REPLY: str = str(_DATA["chitchat_reply"])
