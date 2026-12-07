"""Acronym-definition extraction, Schwartz-Hearst style.

Handles both orders found in technical writing:

* ``National Aeronautics and Space Administration (NASA)``
* ``NASA (National Aeronautics and Space Administration)``

A candidate pair is accepted only if the acronym's letters match the
initials of the definition's content words (stopwords such as *and* /
*of* may be skipped), which rejects parentheticals like ``(see Fig. 1)``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_STOP = {"and", "of", "the", "for", "in", "on", "to", "a", "an", "&"}
_ACRONYM_RE = re.compile(r"^[A-Z][A-Z0-9]{1,9}$")
_PAREN_RE = re.compile(r"\(([^()]{1,80})\)")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\-']*")


@dataclass(frozen=True)
class AcronymPair:
    acronym: str
    definition: str


def _matches(acronym: str, definition_words: list[str]) -> bool:
    initials = "".join(
        w[0].upper() for w in definition_words if w.lower() not in _STOP
    )
    return initials == acronym


def _definition_before(text: str, paren_start: int, acronym: str) -> str | None:
    words = _WORD_RE.findall(text[:paren_start])
    # Shortest window first; allow a few extra words for stopwords.
    for size in range(len(acronym), len(acronym) + 6):
        if size > len(words):
            break
        window = words[-size:]
        if _matches(acronym, window):
            return " ".join(window)
    return None


def extract_acronyms(text: str) -> list[AcronymPair]:
    """Return deduplicated acronym-definition pairs in order of appearance."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("text must not be empty")

    pairs: list[AcronymPair] = []
    seen: set[str] = set()

    def add(acronym: str, definition: str) -> None:
        if acronym not in seen:
            seen.add(acronym)
            pairs.append(AcronymPair(acronym, definition))

    for match in _PAREN_RE.finditer(text):
        inside = match.group(1).strip()
        if _ACRONYM_RE.match(inside):
            definition = _definition_before(text, match.start(), inside)
            if definition:
                add(inside, definition)
            continue
        # Reverse order: ACRONYM (long form). The token before '(' must
        # be an acronym and the parenthetical its matching definition.
        before = text[:match.start()].rstrip()
        token = before.split()[-1].strip(".,;:") if before.split() else ""
        if _ACRONYM_RE.match(token):
            words = _WORD_RE.findall(inside)
            if words and _matches(token, words):
                add(token, " ".join(words))
    return pairs
