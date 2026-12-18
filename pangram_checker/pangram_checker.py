"""Pangram and lipogram checking, plus shortest pangram window.

A pangram uses every letter a-z at least once; a *perfect* pangram
uses each exactly once (26 letters total).  A lipogram avoids a chosen
letter entirely.  Only ASCII a-z count -- accented letters are ignored.
"""

import string
from collections import Counter

ALPHABET = string.ascii_lowercase


def _validate_text(text):
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("text must not be empty")
    return text


def _letters(text):
    return [c for c in _validate_text(text).lower() if c in ALPHABET]


def missing_letters(text):
    """Sorted string of a-z letters absent from ``text`` ('' if pangram)."""
    present = set(_letters(text))
    return "".join(c for c in ALPHABET if c not in present)


def is_pangram(text):
    """True if every letter a-z appears at least once."""
    return not missing_letters(text)


def is_perfect_pangram(text):
    """True if every letter a-z appears exactly once (26 letters total)."""
    counts = Counter(_letters(text))
    return len(counts) == 26 and all(v == 1 for v in counts.values())


def letter_coverage(text):
    """Fraction of the alphabet present, 0.0 to 1.0."""
    return len(set(_letters(text))) / 26


def _validate_forbidden(forbidden):
    if not isinstance(forbidden, str) or not forbidden.strip():
        raise ValueError("forbidden must be a non-empty string of letters")
    letters = forbidden.lower()
    if not all(c in ALPHABET for c in letters):
        raise ValueError(f"forbidden must contain letters a-z only, got {forbidden!r}")
    return set(letters)


def lipogram_violations(text, forbidden):
    """Count of occurrences of the forbidden letter(s) in ``text``."""
    banned = _validate_forbidden(forbidden)
    return sum(1 for c in _letters(text) if c in banned)


def is_lipogram(text, forbidden):
    """True if ``text`` never uses the forbidden letter(s), e.g. 'e'."""
    return lipogram_violations(text, forbidden) == 0


def shortest_pangram_window(text):
    """Shortest substring of ``text`` containing all 26 letters, or None.

    Sliding window over letter positions; the returned slice is from
    the original text, so interior spaces/punctuation are kept.  Ties
    go to the earliest window.
    """
    _validate_text(text)
    positions = [(i, c) for i, c in enumerate(text.lower()) if c in ALPHABET]
    counts, have, left = Counter(), 0, 0
    best = None  # (length, start_index, end_index)
    for right, (pos, ch) in enumerate(positions):
        if counts[ch] == 0:
            have += 1
        counts[ch] += 1
        while have == 26:
            start, end = positions[left][0], pos
            if best is None or end - start < best[0]:
                best = (end - start, start, end)
            drop = positions[left][1]
            counts[drop] -= 1
            if counts[drop] == 0:
                have -= 1
            left += 1
    if best is None:
        return None
    return text[best[1]:best[2] + 1]


def analyze(text):
    """Bundle: pangram flags, missing letters, coverage, shortest window."""
    letters = _letters(text)
    window = shortest_pangram_window(text)
    return {
        "letter_count": len(letters),
        "distinct_letters": len(set(letters)),
        "coverage": letter_coverage(text),
        "missing_letters": missing_letters(text),
        "is_pangram": is_pangram(text),
        "is_perfect_pangram": is_perfect_pangram(text),
        "shortest_window": window,
        "shortest_window_length": len(window) if window is not None else None,
    }
