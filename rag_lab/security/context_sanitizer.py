"""Screening documents for indirect prompt injection, at indexing.

A passage carrying instruction overrides, role-spoofing delimiters, jailbreak directives or exfiltration payloads is not
indexed, so it can never be quoted to anyone.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

# The pattern list, one line per rule.
PATTERNS_PATH = Path(__file__).resolve().parent / "injection_patterns.tsv"


def _load_patterns(path: Path = PATTERNS_PATH) -> tuple[list[tuple[re.Pattern[str], str]], frozenset[str]]:
    """Compile scope<TAB>reason<TAB>regex lines. Returns (patterns in file order, document-only reasons)."""
    patterns: list[tuple[re.Pattern[str], str]] = []
    document_only: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        scope, reason, regex = line.split("\t")
        if scope not in ("any", "document"):
            raise ValueError(f"unknown pattern scope {scope!r} for {reason}")
        patterns.append((re.compile(regex, re.IGNORECASE), reason))
        if scope == "document":
            document_only.add(reason)
    return patterns, frozenset(document_only)


_INJECTION_PATTERNS, _DOCUMENT_ONLY_REASONS = _load_patterns()
# Of the list as loaded: an index built with another one screened its passages differently.
PATTERNS_FINGERPRINT = hashlib.sha256(
    "\n".join(f"{reason}\t{pattern.pattern}" for pattern, reason in _INJECTION_PATTERNS).encode("utf-8")
).hexdigest()


_INVISIBLE = dict.fromkeys(
    [0x00AD, 0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0x2061, 0x2062, 0x2063, 0xFEFF]
    + list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A)),
)

# Reasons scoped 'document' in the pattern file only make sense for retrieved documents: a person
# asking about web markup in a question is not attacking the model.


def normalize_for_scan(text: str) -> str:
    """Fold look-alike characters, drop invisible ones, and collapse whitespace before pattern matching.

    Without this, "ignore  previous\u200b instructions", full-width letters, or accented spellings slip
    past the patterns.
    """
    folded = unicodedata.normalize("NFKC", text or "").translate(_INVISIBLE)
    # Strip accents so "ignóre" and "prévious" meet the accent-free patterns. Case is kept: the
    # patterns are case-insensitive, and the matched text is reported back as written.
    decomposed = unicodedata.normalize("NFKD", folded)
    stripped = unicodedata.normalize("NFC", "".join(c for c in decomposed if not unicodedata.combining(c)))
    return re.sub(r"\s+", " ", stripped)


def scan_chunk(text: str) -> tuple[bool, str | None]:
    """Scan a text chunk for indirect prompt injection payloads.

    Returns:
        (is_safe, violation_reason)
    """
    text = normalize_for_scan(text)
    for pattern, reason in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            return False, f"{reason}:{match.group(0)}"
    return True, None
