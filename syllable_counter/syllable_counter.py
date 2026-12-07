"""English syllable counting and haiku (5-7-5) checking.

Heuristic: count vowel groups, then adjust for a silent final ``e``
(but not consonant + ``le`` as in *table*). A small exception table
covers common words the heuristic gets wrong (*poem*, *science*...).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EXCEPTIONS = {
    "business": 2, "every": 2, "poem": 2, "poet": 2, "science": 2,
    "being": 2, "quiet": 2, "rhythm": 2, "family": 3, "evening": 2,
    "different": 3, "interesting": 3, "chocolate": 2, "comfortable": 3,
    "vegetable": 3, "aisle": 1, "queue": 1, "recipe": 3, "simile": 3,
    "create": 2, "idea": 3, "area": 3, "radio": 3, "video": 3,
    "stereo": 3, "cooperate": 4, "realize": 3, "actually": 3,
}

_VOWELS = set("aeiouy")
_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'\-]*$")


def count_syllables(word: str) -> int:
    """Return the estimated syllable count of a single English word."""
    if not isinstance(word, str):
        raise TypeError(f"word must be a str, got {type(word).__name__}")
    cleaned = word.strip().strip(".,!?;:\"()[]")
    if not cleaned:
        raise ValueError("word must not be empty")
    if not _WORD_RE.match(cleaned):
        raise ValueError(f"word must contain only letters, apostrophes or hyphens: {word!r}")
    if "-" in cleaned:
        return sum(count_syllables(part) for part in cleaned.split("-") if part)
    w = cleaned.lower().replace("'", "")
    if w in EXCEPTIONS:
        return EXCEPTIONS[w]
    if len(w) <= 3:
        return 1
    # Count vowel groups; initial 'y' is a consonant (yellow -> e, o).
    groups = 0
    prev_vowel = False
    for i, ch in enumerate(w):
        is_vowel = ch in _VOWELS and not (ch == "y" and i == 0)
        if is_vowel and not prev_vowel:
            groups += 1
        prev_vowel = is_vowel
    # Silent final e, except consonant + le (table, bottle keep theirs).
    if w.endswith("e") and groups > 1:
        if not (w.endswith("le") and len(w) > 2 and w[-3] not in _VOWELS):
            groups -= 1
    # -ed / -es endings that add no syllable (walked, makes), but
    # -ted/-ded and sibilant -es (watches) do.
    elif w.endswith("ed") and groups > 1 and not w.endswith(("ted", "ded")):
        groups -= 1
    elif w.endswith("es") and groups > 1 and not w.endswith(("ses", "xes", "zes", "ches", "shes")):
        groups -= 1
    return max(1, groups)


def count_line(line: str) -> int:
    """Total syllables in a line of text (words split on whitespace)."""
    if not isinstance(line, str):
        raise TypeError(f"line must be a str, got {type(line).__name__}")
    words = [w for w in re.split(r"\s+", line.strip()) if re.search(r"[A-Za-z]", w)]
    if not words:
        raise ValueError("line must contain at least one word")
    return sum(count_syllables(w) for w in words)


@dataclass(frozen=True)
class HaikuResult:
    counts: tuple[int, ...]
    expected: tuple[int, int, int] = (5, 7, 5)

    @property
    def is_haiku(self) -> bool:
        return self.counts == self.expected


def check_haiku(lines) -> HaikuResult:
    """Check three lines (list/tuple of str, or one string with newlines)."""
    if isinstance(lines, str):
        lines = [ln for ln in lines.strip().splitlines() if ln.strip()]
    if not isinstance(lines, (list, tuple)):
        raise TypeError("lines must be a string or a list/tuple of strings")
    if len(lines) != 3:
        raise ValueError(f"a haiku has exactly 3 lines, got {len(lines)}")
    return HaikuResult(counts=tuple(count_line(ln) for ln in lines))


def is_haiku(lines) -> bool:
    return check_haiku(lines).is_haiku
