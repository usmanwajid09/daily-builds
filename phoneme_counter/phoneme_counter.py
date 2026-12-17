"""Grapheme-to-phoneme heuristic mapping and phoneme counting.

Maps English spelling to ARPAbet-style phoneme symbols with ordered
rules: multi-letter graphemes first (``tch`` -> CH, ``sh`` -> SH,
``ph`` -> F, ``ee`` -> IY, ...), then single letters with context
(soft ``c``/``g`` before e/i/y, silent final ``e``).  Counts phoneme
frequencies over words/text and compares two words' phoneme sets.

English spelling is famously irregular, so this is a heuristic, not
a pronouncing dictionary: *though*, *cough* and *read* (present vs
past) will not all come out right, and stress is not marked.
"""

import re
from collections import Counter

# Ordered longest-first; checked before single letters.
_DIGRAPHS = (
    ("tch", ("CH",)),
    ("dge", ("JH",)),
    ("igh", ("AY",)),
    ("eau", ("OW",)),
    ("sh", ("SH",)),
    ("ch", ("CH",)),
    ("th", ("TH",)),      # voiced DH in "the/this" not distinguished
    ("ph", ("F",)),
    ("wh", ("W",)),
    ("ck", ("K",)),
    ("ng", ("NG",)),
    ("qu", ("K", "W")),
    ("gh", ()),           # usually silent: night, though (not cough)
    ("ee", ("IY",)),
    ("ea", ("IY",)),
    ("oo", ("UW",)),
    ("ou", ("AW",)),
    ("ow", ("AW",)),
    ("oi", ("OY",)),
    ("oy", ("OY",)),
    ("ai", ("EY",)),
    ("ay", ("EY",)),
    ("oa", ("OW",)),
    ("au", ("AO",)),
    ("aw", ("AO",)),
    ("ie", ("IY",)),
    ("ue", ("UW",)),
    ("ui", ("UW",)),
    ("ei", ("EY",)),
    ("ey", ("EY",)),
    ("er", ("ER",)),
    ("ar", ("AA", "R")),
    ("or", ("AO", "R")),
    ("ir", ("ER",)),
    ("ur", ("ER",)),
)

_SINGLE = {
    "a": ("AE",), "b": ("B",), "d": ("D",), "e": ("EH",),
    "f": ("F",), "h": ("HH",), "i": ("IH",), "j": ("JH",),
    "k": ("K",), "l": ("L",), "m": ("M",), "n": ("N",),
    "o": ("AA",), "p": ("P",), "r": ("R",), "s": ("S",),
    "t": ("T",), "u": ("AH",), "v": ("V",), "w": ("W",),
    "z": ("Z",),
}

VOWEL_PHONEMES = frozenset(
    {"AE", "EH", "IH", "AA", "AH", "IY", "UW", "AW", "OY", "EY",
     "OW", "AO", "AY", "ER"})

_WORD_RE = re.compile(r"[a-z']+")


def _validate_word(word):
    if not isinstance(word, str):
        raise ValueError(f"word must be a string, got {type(word).__name__}")
    cleaned = word.strip().lower().strip("'")
    if not cleaned:
        raise ValueError("word must not be empty")
    if not all(c.isalpha() or c == "'" for c in cleaned):
        raise ValueError(f"word must contain letters only, got {word!r}")
    return cleaned.replace("'", "")


def _validate_text(text):
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    if not _WORD_RE.findall(text.lower()):
        raise ValueError("text must contain at least one word")
    return text


def _single_letter_phonemes(word, i):
    ch = word[i]
    nxt = word[i + 1] if i + 1 < len(word) else ""
    if ch == "c":
        return ("S",) if nxt in "eiy" else ("K",)
    if ch == "g":
        return ("JH",) if nxt in "eiy" else ("G",)
    if ch == "x":
        return ("K", "S")
    if ch == "y":
        # Word-initial y is a consonant glide; elsewhere vowel-like.
        return ("Y",) if i == 0 else ("IY",)
    if ch == "e" and i == len(word) - 1 and len(word) > 2:
        # Silent final e when another vowel letter precedes it.
        if any(c in "aeiou" for c in word[:-1]):
            return ()
    return _SINGLE.get(ch, ())


def grapheme_to_phonemes(word):
    """Heuristic phoneme sequence for one word, e.g. ship -> [SH, IH, P]."""
    cleaned = _validate_word(word)
    phonemes = []
    i = 0
    while i < len(cleaned):
        for grapheme, sounds in _DIGRAPHS:
            if cleaned.startswith(grapheme, i):
                phonemes.extend(sounds)
                i += len(grapheme)
                break
        else:
            phonemes.extend(_single_letter_phonemes(cleaned, i))
            i += 1
    return phonemes


def count_phonemes(text):
    """Counter-style dict of phoneme -> count over a word or text."""
    _validate_text(text)
    counts = Counter()
    for word in _WORD_RE.findall(text.lower()):
        counts.update(grapheme_to_phonemes(word))
    return dict(counts)


def phoneme_frequency(text):
    """Phoneme counts sorted most-common first: list of (phoneme, n)."""
    return Counter(count_phonemes(text)).most_common()


def analyze_word(word):
    """Phoneme profile of one word as a dict."""
    cleaned = _validate_word(word)
    phonemes = grapheme_to_phonemes(cleaned)
    vowels = [p for p in phonemes if p in VOWEL_PHONEMES]
    return {
        "word": cleaned,
        "phonemes": phonemes,
        "phoneme_count": len(phonemes),
        "vowel_phonemes": vowels,
        "syllable_estimate": max(1, len(vowels)),
        "consonant_phonemes": [p for p in phonemes
                               if p not in VOWEL_PHONEMES],
    }


def analyze_text(text):
    """Phoneme statistics over a whole text as a dict."""
    _validate_text(text)
    words = _WORD_RE.findall(text.lower())
    frequency = phoneme_frequency(text)
    total = sum(n for _, n in frequency)
    vowel_total = sum(n for p, n in frequency if p in VOWEL_PHONEMES)
    return {
        "word_count": len(words),
        "total_phonemes": total,
        "distinct_phonemes": len(frequency),
        "avg_phonemes_per_word": total / len(words),
        "vowel_phoneme_fraction": vowel_total / total if total else 0.0,
        "most_common_phoneme": frequency[0] if frequency else None,
        "frequency": frequency,
    }


def compare_words(word_a, word_b):
    """Compare two words' phoneme sets (shared/unique, Jaccard)."""
    a = grapheme_to_phonemes(word_a)
    b = grapheme_to_phonemes(word_b)
    set_a, set_b = set(a), set(b)
    union = set_a | set_b
    return {
        "word_a": _validate_word(word_a),
        "word_b": _validate_word(word_b),
        "phonemes_a": a,
        "phonemes_b": b,
        "shared": sorted(set_a & set_b),
        "only_a": sorted(set_a - set_b),
        "only_b": sorted(set_b - set_a),
        "jaccard": len(set_a & set_b) / len(union) if union else 1.0,
        "same_phonemes": a == b,
    }
