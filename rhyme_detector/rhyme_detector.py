"""Rhyme detection and rhyme-scheme labelling.

Words in the small embedded pronouncing dictionary map to a phonetic
ending (from the stressed vowel onward, e.g. *light*/*night* -> "AYT").
Unknown words fall back to a normalized orthographic ending: strip a
silent ``e``, fold common digraphs, and take the text from the last
vowel group onward. Two different words rhyme when their keys match.
"""

from __future__ import annotations

import re

PRONOUNCING = {
    "cat": "AT", "hat": "AT", "bat": "AT", "flat": "AT",
    "day": "AY", "way": "AY", "say": "AY", "sky": "AY", "fly": "AY",
    "light": "AYT", "night": "AYT", "bright": "AYT", "flight": "AYT",
    "love": "UV", "dove": "UV", "above": "UV", "move": "OOV",
    "blue": "OO", "true": "OO", "you": "OO", "through": "OO",
    "tree": "EE", "free": "EE", "sea": "EE", "be": "EE",
    "heart": "ART", "part": "ART", "start": "ART",
    "moon": "OON", "soon": "OON", "june": "OON", "tune": "OON",
    "rain": "AYN", "again": "EN", "pain": "AYN", "lane": "AYN",
    "fire": "AYR", "higher": "AYR", "desire": "AYR",
    "gold": "OLD", "cold": "OLD", "old": "OLD", "hold": "OLD",
    "song": "ONG", "long": "ONG", "strong": "ONG",
    "time": "AYM", "rhyme": "AYM", "climb": "AYM",
    "stone": "OHN", "alone": "OHN", "known": "OHN",
    "breath": "ETH", "death": "ETH",
    "dream": "EEM", "stream": "EEM", "seem": "EEM",
}

_FOLDS = [("igh", "y"), ("ph", "f"), ("ck", "k"), ("ough", "uff"),
          ("augh", "aw"), ("eau", "o"), ("ue", "u"), ("ie", "y")]


def _clean(word) -> str:
    if not isinstance(word, str):
        raise TypeError(f"word must be a str, got {type(word).__name__}")
    cleaned = word.strip().strip(".,!?;:\"'()[]").lower()
    if not cleaned or not cleaned.isalpha():
        raise ValueError(f"word must be a single alphabetic word: {word!r}")
    return cleaned


def rhyme_key(word: str) -> str:
    """Phonetic-ish ending used to decide whether words rhyme."""
    w = _clean(word)
    if w in PRONOUNCING:
        return PRONOUNCING[w]
    s = w
    for old, new in _FOLDS:
        s = s.replace(old, new)
    if s.endswith("e") and len(s) > 2 and s[-2] not in "aeiou":
        s = s[:-1]  # silent e: cake -> cak, like bake
    # Ending = from the last vowel group to the end of the word.
    matches = list(re.finditer(r"[aeiouy]+", s))
    if not matches:
        return s.upper()
    return s[matches[-1].start():].upper()


def do_rhyme(a: str, b: str) -> bool:
    """True if two different words rhyme (identical words do not count)."""
    wa, wb = _clean(a), _clean(b)
    if wa == wb:
        return False
    return rhyme_key(wa) == rhyme_key(wb)


def find_rhymes(word: str, candidates) -> list[str]:
    """Return the candidates (in order) that rhyme with ``word``."""
    _clean(word)
    if isinstance(candidates, str) or not hasattr(candidates, "__iter__"):
        raise TypeError("candidates must be an iterable of words, not a string")
    return [c for c in candidates if do_rhyme(word, c)]


def _last_word(line: str) -> str:
    words = re.findall(r"[A-Za-z']+", line)
    if not words:
        raise ValueError(f"line contains no word: {line!r}")
    return words[-1]


def rhyme_scheme(poem) -> str:
    """Label line endings ABAB-style; rhyming lines share a letter.

    ``poem`` is a list/tuple of lines or one string with newlines.
    """
    if isinstance(poem, str):
        lines = [ln for ln in poem.strip().splitlines() if ln.strip()]
    elif isinstance(poem, (list, tuple)):
        lines = list(poem)
    else:
        raise TypeError("poem must be a string or a list/tuple of lines")
    if not lines:
        raise ValueError("poem must contain at least one line")
    endings = [_last_word(ln) for ln in lines]
    labels: list[str] = []
    next_label = 0
    for i, ending in enumerate(endings):
        label = None
        for j in range(i):
            if do_rhyme(ending, endings[j]):
                label = labels[j]
                break
        if label is None:
            if next_label >= 26:
                raise ValueError("rhyme scheme needs more than 26 distinct labels")
            label = chr(ord("A") + next_label)
            next_label += 1
        labels.append(label)
    return "".join(labels)
