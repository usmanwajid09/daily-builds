"""Vowel harmony analysis (Finnish/Turkish-style heuristic, stdlib only).

Many languages require all vowels in a word to agree in "backness":
front vowels (e, i, y, ä, ö, ü) do not mix with back vowels
(a, o, u, ı).  In Finnish, e and i are *neutral* -- they may appear
with either group.  This module classifies vowels (backness, rounding,
height), checks individual words for harmony, and scores whole texts.

This is a heuristic over spelling: it knows the Finnish/Turkish vowel
letters, not pronunciation, loanword exceptions, or compound-word
boundaries (where harmony legitimately resets).
"""

import re
import unicodedata

# vowel -> (backness, rounded, height)
_VOWELS = {
    "a": ("back", False, "low"),
    "o": ("back", True, "mid"),
    "u": ("back", True, "high"),
    "ı": ("back", False, "high"),   # Turkish dotless i
    "e": ("front", False, "mid"),
    "i": ("front", False, "high"),
    "y": ("front", True, "high"),   # Finnish y = /y/, not English /j/
    "ä": ("front", False, "low"),
    "ö": ("front", True, "mid"),
    "ü": ("front", True, "high"),
    "ə": ("front", False, "mid"),   # schwa, treated as front-neutral-ish
}

#: Vowels that (Finnish-style) may co-occur with either group.
NEUTRAL_VOWELS = frozenset("ei")

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def _base_letter(ch):
    """Fold accented letters to their base (é -> e), keeping ä/ö/ü/ı."""
    if ch in _VOWELS:
        return ch
    decomposed = unicodedata.normalize("NFD", ch)
    base = "".join(c for c in decomposed if not unicodedata.combining(c))
    return base if len(base) == 1 else ch


def _validate_word(word):
    if not isinstance(word, str):
        raise ValueError(f"word must be a string, got {type(word).__name__}")
    cleaned = word.strip().lower()
    if not cleaned:
        raise ValueError("word must not be empty")
    if not cleaned.isalpha():
        raise ValueError(f"word must contain letters only, got {word!r}")
    return cleaned


def _validate_text(text):
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if not _WORD_RE.findall(text):
        raise ValueError("text must contain at least one word")
    return text


def is_vowel(ch):
    """True if ``ch`` is a known vowel letter (accent-folded)."""
    if not isinstance(ch, str) or len(ch) != 1:
        raise ValueError(f"expected a single character, got {ch!r}")
    return _base_letter(ch.lower()) in _VOWELS


def classify_vowel(ch):
    """Classify one vowel: dict with backness, rounded, height, neutral."""
    if not isinstance(ch, str) or len(ch) != 1:
        raise ValueError(f"expected a single character, got {ch!r}")
    vowel = _base_letter(ch.lower())
    if vowel not in _VOWELS:
        raise ValueError(f"{ch!r} is not a known vowel letter")
    backness, rounded, height = _VOWELS[vowel]
    return {
        "vowel": vowel,
        "backness": backness,
        "rounded": rounded,
        "height": height,
        "neutral": vowel in NEUTRAL_VOWELS,
    }


def extract_vowels(word):
    """The vowel letters of a word, in order (accent-folded, lower-case)."""
    cleaned = _validate_word(word)
    return [c for c in (_base_letter(ch) for ch in cleaned) if c in _VOWELS]


def check_harmony(word):
    """Check one word for front/back vowel harmony.

    Returns a dict: ``harmonious`` (no non-neutral front+back mix),
    ``dominant`` ('front' / 'back' / 'neutral' / None if no vowels),
    the vowel list, and front/back/neutral counts.
    """
    cleaned = _validate_word(word)
    vowels = extract_vowels(cleaned)
    front = back = neutral = 0
    for vowel in vowels:
        if vowel in NEUTRAL_VOWELS:
            neutral += 1
        elif _VOWELS[vowel][0] == "front":
            front += 1
        else:
            back += 1
    if front and back:
        dominant = "mixed"
    elif front:
        dominant = "front"
    elif back:
        dominant = "back"
    elif neutral:
        dominant = "neutral"
    else:
        dominant = None
    return {
        "word": cleaned,
        "vowels": vowels,
        "front_count": front,
        "back_count": back,
        "neutral_count": neutral,
        "dominant": dominant,
        "harmonious": not (front and back),
        "has_vowels": bool(vowels),
    }


def is_harmonious(word):
    """True if the word has no non-neutral front+back vowel mix."""
    return check_harmony(word)["harmonious"]


def rounded_vowels(word):
    """The rounded vowels (o, u, y, ö, ü) occurring in a word."""
    return [v for v in extract_vowels(word) if _VOWELS[v][1]]


def analyze_text(text):
    """Harmony profile of a text: per-word checks plus aggregates."""
    _validate_text(text)
    words = _WORD_RE.findall(text.lower())
    checks = [check_harmony(w) for w in words]
    with_vowels = [c for c in checks if c["has_vowels"]]
    harmonious = [c for c in with_vowels if c["harmonious"]]
    return {
        "word_count": len(words),
        "words_with_vowels": len(with_vowels),
        "harmonious_count": len(harmonious),
        "disharmonious_words": [c["word"] for c in with_vowels
                                 if not c["harmonious"]],
        "harmony_score": (len(harmonious) / len(with_vowels)
                          if with_vowels else 0.0),
        "front_words": sum(1 for c in with_vowels
                           if c["dominant"] == "front"),
        "back_words": sum(1 for c in with_vowels
                          if c["dominant"] == "back"),
        "neutral_words": sum(1 for c in with_vowels
                             if c["dominant"] == "neutral"),
        "checks": checks,
    }


def harmony_score(text):
    """Fraction of vowel-bearing words that are harmonious, in [0, 1]."""
    return analyze_text(text)["harmony_score"]
