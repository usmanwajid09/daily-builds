"""Rule-based English morpheme segmentation (stdlib only).

Splits words into prefix + root + suffix(es) using affix lists and
spelling rules, e.g. ``unhappy -> un + happy``,
``running -> run + ing`` (undoubling the stem-final consonant),
``studies -> study + es`` (``i`` back to ``y``),
``teachers -> teach + er + s``.

This is a heuristic segmenter, not a dictionary: it cannot know that
*king* is not ``k + ing`` beyond a minimum-root-length guard, and it
will happily segment words whose "affix" is really part of the root
(*understand -> under + stand*).  Roots are not validated against a
lexicon.
"""

import re
from collections import Counter

# Longest first so e.g. "inter" wins over "in".
PREFIXES = (
    "inter", "trans", "under", "over", "anti", "fore", "semi",
    "super", "auto", "mis", "dis", "pre", "non", "sub", "out",
    "un", "re", "de", "in", "im", "il", "ir", "en", "em",
    "bi", "co", "ex", "pro", "mid",
)

# Longest first so e.g. "ness" wins over "s", "ing" over "g"-less forms.
SUFFIXES = (
    "ization", "isation", "fulness", "ousness", "iveness",
    "ation", "ition", "ution", "ness", "ment", "able", "ible",
    "tion", "sion", "ious", "eous", "less", "ful",
    "ous", "ive", "ity", "ies", "ied", "ier", "iest",
    "ing", "est", "ed", "er", "ly", "es", "s",
)

# Stems that regain a silent 'e' before -ing/-ed (mak -> make).
_E_RESTORE = {
    "mak", "tak", "writ", "danc", "hop", "com", "giv", "liv",
    "mov", "us", "clos", "lik", "lov", "smil", "bak", "rid",
    "driv", "arriv", "decid", "invit", "prepar", "compar",
}

_MIN_ROOT = 3
_WORD_RE = re.compile(r"[a-z]+")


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
    if not _WORD_RE.findall(text.lower()):
        raise ValueError("text must contain at least one word")
    return text


def _strip_suffix(stem, suffix):
    """Root left after removing ``suffix``, with spelling repair."""
    root = stem[: -len(suffix)]
    if suffix in ("ies", "ied", "ier", "iest") and root:
        root = root + "y"            # studies -> study
    elif suffix in ("ness", "ly") and root.endswith("i"):
        root = root[:-1] + "y"       # happiness -> happy
    elif suffix in ("ing", "ed", "er", "est"):
        if len(root) >= 2 and root[-1] == root[-2] and root[-1] not in "aeiou":
            root = root[:-1]         # running -> run, stopped -> stop
        elif root in _E_RESTORE:
            root = root + "e"        # making -> make
    return root


def _suffix_label(suffix):
    """Canonical label: ies/ied count as the -es/-ed family."""
    return {"ies": "es", "ied": "ed", "ier": "er", "iest": "est"}.get(
        suffix, suffix)


def analyze_word(word):
    """Segment one word: dict with prefix, root, suffixes, morphemes."""
    cleaned = _validate_word(word)
    rest = cleaned
    prefix = None
    for candidate in PREFIXES:
        # Allow a 2-letter root after a prefix (redo -> re + do).
        if rest.startswith(candidate) and len(rest) - len(candidate) >= 2:
            prefix = candidate
            rest = rest[len(candidate):]
            break
    suffixes = []
    while True:
        stripped = False
        for candidate in SUFFIXES:
            if not rest.endswith(candidate):
                continue
            root = _strip_suffix(rest, candidate)
            if len(root) < _MIN_ROOT:
                continue
            if candidate == "s" and rest.endswith(("ss", "us", "is")):
                continue             # class, bus, this are not plurals
            if candidate == "es" and not rest[:-2].endswith(
                    ("s", "x", "z", "ch", "sh")):
                continue             # boxes yes, "makes" is make + s
            suffixes.insert(0, _suffix_label(candidate))
            rest = root
            stripped = True
            break
        if not stripped:
            break
    morphemes = ([prefix] if prefix else []) + [rest] + suffixes
    return {
        "word": cleaned,
        "prefix": prefix,
        "root": rest,
        "suffixes": suffixes,
        "morphemes": morphemes,
        "morpheme_count": len(morphemes),
    }


def segment_word(word):
    """Morphemes of one word, e.g. ``['un', 'happy']``."""
    return analyze_word(word)["morphemes"]


def segment_text(text):
    """Segment every word in a text: list of analyze_word dicts."""
    _validate_text(text)
    return [analyze_word(w) for w in _WORD_RE.findall(text.lower())]


def morpheme_stats(text):
    """Aggregate morpheme statistics over a text as a dict."""
    analyses = segment_text(text)
    prefixes = Counter(a["prefix"] for a in analyses if a["prefix"])
    suffixes = Counter(s for a in analyses for s in a["suffixes"])
    roots = Counter(a["root"] for a in analyses)
    total = sum(a["morpheme_count"] for a in analyses)
    return {
        "word_count": len(analyses),
        "total_morphemes": total,
        "avg_morphemes_per_word": total / len(analyses),
        "multi_morpheme_words": sum(
            1 for a in analyses if a["morpheme_count"] > 1),
        "multi_morpheme_fraction": (
            sum(1 for a in analyses if a["morpheme_count"] > 1)
            / len(analyses)),
        "distinct_roots": len(roots),
        "common_prefixes": prefixes.most_common(),
        "common_suffixes": suffixes.most_common(),
        "common_roots": roots.most_common(5),
    }
