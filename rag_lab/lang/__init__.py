"""English word lists and text folding shared by retrieval, grading and the extractive fallback.

Every comparison runs on folded text: case-folded and stripped of diacritics, so "Café" matches "cafe" and a
document in another script still splits into words.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

_DATA: dict = json.loads((Path(__file__).resolve().parent / "data" / "en.json").read_text(encoding="utf-8"))
_WORD = re.compile(r"[^\W_]+")


def fold(text: str) -> str:
    """Case-fold and strip diacritics (NFKD, drop combining marks). ß -> ss, final ς -> σ."""
    decomposed = unicodedata.normalize("NFKD", (text or "").casefold())
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if not unicodedata.combining(c)))


def words(text: str) -> list[str]:
    """Folded words: letters and digits in any script, never underscores."""
    return _WORD.findall(fold(text))


def _folded_set(key: str) -> frozenset[str]:
    return frozenset(fold(w) for w in _DATA[key])


STOPWORDS: frozenset[str] = _folded_set("stopwords")
NEGATIONS: frozenset[str] = _folded_set("negations")
CHITCHAT_WORDS: frozenset[str] = _folded_set("chitchat_words")
CHITCHAT_PHRASES: tuple[str, ...] = tuple(sorted(" ".join(words(p)) for p in _DATA["chitchat_phrases"]))
CHITCHAT_EXAMPLES: tuple[str, ...] = tuple(_DATA["chitchat_examples"])
CHITCHAT_REPLY: str = str(_DATA["chitchat_reply"])
NUMBER_WORDS: dict[str, str] = {fold(k): v for k, v in _DATA["number_words"].items()}
# "one" is also an article-like word: counting it as a stated "1" would make answers look like they invent a figure.
ARTICLE_NUMBERS: frozenset[str] = _folded_set("article_numbers")
NO_INFO_MARKERS: tuple[str, ...] = tuple(sorted({fold(m) for m in _DATA["no_info_markers"]}))
# What a refusal talks about ("the documents", "the context"), as opposed to a claim about the subject itself.
SOURCE_WORDS: tuple[str, ...] = tuple(sorted(_folded_set("source_words")))
_ATTRIBUTION = re.compile("^(?:" + "|".join(re.escape(fold(x)) for x in _DATA["attribution_prefixes"]) + r")\s*,?\s*")
# Longest first, so "ing" is tried before "s".
STEM_SUFFIXES: tuple[str, ...] = tuple(sorted(_folded_set("stem_suffixes"), key=len, reverse=True))


def same_word(a: str, b: str) -> bool:
    """Inflection-tolerant match of folded words: "γαμο" ~ "γαμου", "reporter" ~ "reportes", "flight" ~ "flights"."""
    if a == b:
        return True
    shorter, longer = sorted((a, b), key=len)
    if len(shorter) >= 4 and longer.startswith(shorter):
        return True
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    return common >= 5


def names_the_sources(sentence: str) -> bool:
    folded = fold(sentence)
    return any(word in folded for word in SOURCE_WORDS)


def strip_attribution(sentence: str) -> str:
    """Drop a leading "According to the documents," so only the claim is judged."""
    folded = fold(sentence)
    match = _ATTRIBUTION.match(folded)
    if not match:
        return sentence
    consumed = len(match.group(0))
    if len(folded) == len(sentence):
        rest = sentence[consumed:]
    else:
        # fold() expands some characters (ß -> ss), so folded offsets are not original offsets: walk
        # the original text until its folded length covers the matched prefix.
        used = 0
        cut = len(sentence)
        for index, char in enumerate(sentence):
            used += len(fold(char))
            if used >= consumed:
                cut = index + 1
                break
        rest = sentence[cut:]
    rest = rest.strip()
    return rest[:1].upper() + rest[1:] if rest else sentence


def is_no_info_sentence(sentence: str) -> bool:
    """True for a sentence that only says the documents lack something ("The documents do not mention the
    dress code."). It makes no claim to check. A sentence that also states a figure is not skipped."""
    folded = fold(sentence)
    return any(marker in folded for marker in NO_INFO_MARKERS) and not re.search(r"\d", sentence)
