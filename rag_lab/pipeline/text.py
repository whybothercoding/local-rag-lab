"""Language heuristics shared by retrieval and grading: content words, coverage, and stated numbers.

Everything compares folded words (rag_lab.lang): any script, case- and accent-insensitive.
"""
from __future__ import annotations

from typing import List
import re


from rag_lab.lang import (
    ARTICLE_NUMBERS, NUMBER_WORDS, STEM_SUFFIXES, STOPWORDS, fold, is_no_info_sentence, names_the_sources,
    replace_compound_numbers, words,
)

# Folded words in any script (see rag_lab.lang): kept under this name for the graders and the router.
_WORD = re.compile(r"[^\W_]+")
_NUMBER_WORDS = NUMBER_WORDS


_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s")


def _numbers(text: str, *, include_one: bool = True) -> set[str]:
    """Numbers in a text, with spelled-out ones folded to digits ("five" == "5", "1,000" == "1000")."""
    lowered = replace_compound_numbers(re.sub(r"(?<=\d),(?=\d{3}\b)", "", fold(text)))
    found = {m.rstrip(".,:") for m in _NUMBER.findall(lowered)}
    found |= {
        NUMBER_WORDS[w]
        for w in words(lowered)
        if w in NUMBER_WORDS and (include_one or w not in ARTICLE_NUMBERS)
    }
    return found


def _unsupported_numbers(generation: str, documents: List[str], question: str) -> set[str]:
    """Numbers an answer states that neither the retrieved context nor the question contains."""
    stated = _numbers(_LIST_MARKER.sub("", generation), include_one=False)
    return stated - _numbers(" ".join(documents)) - _numbers(question)


def _keywords(text: str) -> list[str]:
    """Distinct content words in order, dropping filler. Used to turn a question into a search query."""
    seen: dict[str, None] = {}
    for word in words(text):
        if word not in STOPWORDS and (len(word) >= 3 or word.isdigit() or re.fullmatch(r"[^\W\d_]\d+", word)):
            seen.setdefault(word)
    return list(seen)


def _stem_variants(words: list[str]) -> list[str]:
    variants: dict[str, None] = {}
    for word in words:
        for suffix in STEM_SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                variants.setdefault(word[: -len(suffix)])
                break
    return [v for v in variants if v not in words]


def _content_terms(text: str) -> set[str]:
    return {word for word in words(text) if len(word) >= 4 and word not in STOPWORDS}


def _coverage(query_terms: set[str], chunk: str) -> float:
    """Share of the query's content words that appear in one chunk."""
    if not query_terms:
        return 0.0
    return len(query_terms & set(words(chunk))) / len(query_terms)


# Sentence ends: . ! ? followed by whitespace, and ; only after a Greek letter (the Greek question mark; in
# German and French ";" joins clauses). Not after a lone one- or two-digit number ("2. Klasse",
# "1. Januar"); times and decimals ("02:00", "4.5") never meet whitespace.
_SENTENCE_END = re.compile(r"(?:(?<=[.!?])(?<!\b\d\.)(?<!\b\d\d\.)|(?<=[\u0370-\u03ff\u1f00-\u1fff];))\s+")
_BULLET = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+")


# A full stop that does not end a sentence: an initial after a name or another initial ("Nicholas E. Golovin",
# "J. R. R. Tolkien"; a lone capital after a lowercase word, "clades of the Y.", is a sentence end), a title or common abbreviation ("St. Johns River", "Dr. Weber", "z. B."), a dotted one ("e.g.", "U.S.").
# "etc." and "No." can end a sentence, so they are left out; a wrongly joined pair is only a longer sentence,
# while a wrongly cut one quotes half a name.
_ABBREVIATION_END = re.compile(
    r"(?:(?<![^\W\d_])(?:St|Ste|Dr|Mr|Mrs|Ms|Prof|Jr|Sr|vs|Mt|Ft|Nr|Hr|Fr|Mme|Mlle|ca|bzw|Mio|Mrd|Abb|cf)"
    r")\.$"
)
_INITIAL_END = re.compile(r"(?:^|\b[A-ZÀ-ÖØ-Þ\u0391-\u03a9]\w*\.? )[A-ZÀ-ÖØ-Þ\u0391-\u03a9]\.$")
_DOTTED_END = re.compile(r"\b(?:e\.g|i\.e|z\. ?B|d\. ?h|u\. ?a|U\.S|U\.K)\.$")
# The spaced German forms are cut in their middle as well: "z." | "B." must become one before _DOTTED_END can see it.
_SPACED_HALVES = ((re.compile(r"\bz\.$"), "B."), (re.compile(r"\bd\.$"), "h."), (re.compile(r"\bu\.$"), "a."))


def _join_abbreviations(parts: list[str]) -> list[str]:
    """Re-join fragments that a full stop cut inside a name or abbreviation."""
    joined: list[str] = []
    for part in parts:
        previous = joined[-1] if joined else ""
        halves = any(end.search(previous) and part.startswith(rest) for end, rest in _SPACED_HALVES)
        if halves or _DOTTED_END.search(previous) or ((_ABBREVIATION_END.search(previous) or _INITIAL_END.search(previous)) and part[:1].isupper()):
            joined[-1] = f"{previous} {part}"
        else:
            joined.append(part)
    return joined


def split_prose(text: str) -> list[str]:
    """Sentences of one run of prose (no bullets, no line breaks)."""
    return _join_abbreviations([s.strip() for s in _SENTENCE_END.split(text) if s.strip()])


def only_says_no_info(sentence: str) -> bool:
    """True when every part of a sentence only says the documents lack something, so there is nothing to check.

    Judged on the parts as cut at every full stop, not on the re-joined sentence: `_join_abbreviations` may glue a
    real claim onto "... not mention Building C.", and that claim must still be checked against the sources.
    """
    return all(is_no_info_sentence(part) for part in _SENTENCE_END.split(sentence) if part.strip())


def is_refusal(answer: str) -> bool:
    """True when a whole answer only says the documents lack the information, in the model's own words.

    Every sentence must say something is missing *and* name the sources: "The warranty does not provide coverage
    for water damage" is a claim, "The documents do not mention a warranty" is a refusal.
    """
    sentences = split_sentences(answer)
    return bool(sentences) and all(only_says_no_info(s) and names_the_sources(s) for s in sentences)


def split_sentences(text: str) -> list[str]:
    """Sentences of an answer, one per bullet or line, for checking each claim on its own."""
    sentences: list[str] = []
    for line in _BULLET.sub("", text).splitlines():
        sentences += split_prose(line)
    return sentences
