"""Rhyme detection and poem rhyme-scheme analysis (spelling heuristic).

The rhyme key of a word is everything from its last vowel cluster to
the end, after dropping a silent final ``e``: ``cat``/``hat`` -> ``at``,
``night``/``light`` -> ``ight``, ``cake``/``bake`` -> ``ak``.

This is an orthographic heuristic, not a pronouncing dictionary.  It
cannot know that *love*/*move* do not rhyme, that *through*/*though*
differ, or where stress falls, so treat results as a first pass for
regularly-spelled verse rather than ground truth.
"""

import re

_VOWELS = frozenset("aeiou")
_WORD_RE = re.compile(r"[a-z']+")


def _validate_word(word, name="word"):
    if not isinstance(word, str):
        raise ValueError(f"{name} must be a string, got {type(word).__name__}")
    cleaned = word.strip().lower().strip("'.,!?;:\"()")
    if not cleaned:
        raise ValueError(f"{name} must not be empty")
    if not all(c.isalpha() or c == "'" for c in cleaned):
        raise ValueError(f"{name} must contain letters only, got {word!r}")
    return cleaned.replace("'", "")


def _validate_word_list(words):
    if isinstance(words, str) or not isinstance(words, (list, tuple)):
        raise ValueError("words must be a list or tuple of strings")
    return [_validate_word(w, "each word") for w in words]


def rhyme_key(word):
    """Return the rhyme key: last vowel cluster onwards (silent e dropped)."""
    w = _validate_word(word)
    if len(w) > 2 and w.endswith("e") and w[-2] not in _VOWELS:
        w = w[:-1]
    # Find the start of the last vowel cluster; y counts if no aeiou.
    for vowels in (_VOWELS, frozenset("y")):
        i = len(w) - 1
        while i >= 0 and w[i] not in vowels:
            i -= 1
        if i < 0:
            continue
        while i >= 0 and w[i] in vowels:
            i -= 1
        key = w[i + 1:]
        # Collapse doubled vowels so door/more share the key 'or'.
        return re.sub(r"([aeiou])\1+", r"\1", key)
    return w  # no vowel at all, e.g. "brr": whole word is the key


def _split_key(key):
    """Split a rhyme key into (vowel cluster, coda consonants)."""
    i = 0
    while i < len(key) and key[i] in _VOWELS | {"y"}:
        i += 1
    return key[:i], key[i:]


def rhyme_type(word_a, word_b):
    """Classify a pair: 'identical', 'perfect', 'slant', or 'none'.

    Perfect = same rhyme key.  Slant = keys share the vowel cluster
    xor the coda (``cat``/``cap`` share the vowel, ``cat``/``bit``
    share the coda), the classic near-rhyme pattern.
    """
    a, b = _validate_word(word_a, "word_a"), _validate_word(word_b, "word_b")
    if a == b:
        return "identical"
    key_a, key_b = rhyme_key(a), rhyme_key(b)
    if key_a == key_b:
        return "perfect"
    vowel_a, coda_a = _split_key(key_a)
    vowel_b, coda_b = _split_key(key_b)
    if (vowel_a == vowel_b) != (coda_a == coda_b) and (vowel_a or coda_a):
        # Require the shared part to be non-empty.
        if (vowel_a == vowel_b and vowel_a) or (coda_a == coda_b and coda_a):
            return "slant"
    return "none"


def is_perfect_rhyme(word_a, word_b):
    """True if the words have the same rhyme key (identical counts)."""
    return rhyme_type(word_a, word_b) in ("perfect", "identical")


def is_slant_rhyme(word_a, word_b):
    """True only for slant (near) rhymes, not perfect ones."""
    return rhyme_type(word_a, word_b) == "slant"


def find_rhymes(word, words, include_slant=False):
    """Return words from ``words`` that rhyme with ``word``, in order.

    The word itself is excluded; duplicates in the list are kept once.
    """
    target = _validate_word(word)
    seen, out = set(), []
    for candidate in _validate_word_list(words):
        if candidate == target or candidate in seen:
            continue
        seen.add(candidate)
        kind = rhyme_type(target, candidate)
        if kind == "perfect" or (include_slant and kind == "slant"):
            out.append(candidate)
    return out


def end_word(line):
    """Return the last word of a poem line, lowercased."""
    if not isinstance(line, str):
        raise ValueError(f"line must be a string, got {type(line).__name__}")
    found = _WORD_RE.findall(line.lower())
    if not found:
        raise ValueError(f"line contains no words: {line!r}")
    return found[-1].strip("'")


def _validate_lines(lines):
    if isinstance(lines, str):
        lines = lines.splitlines()
    if not isinstance(lines, (list, tuple)):
        raise ValueError("lines must be a string or a list/tuple of strings")
    cleaned = [ln for ln in lines if isinstance(ln, str) and ln.strip()]
    if len(cleaned) != len([ln for ln in lines if ln != ""]):
        raise ValueError("every line must be a string")
    if not cleaned:
        raise ValueError("poem must contain at least one non-empty line")
    return cleaned


def rhyme_scheme(lines):
    """Return the rhyme scheme, e.g. 'ABAB', from lines' end words.

    Lines whose end words share a rhyme key share a letter; letters
    are assigned in order of first appearance (A, B, C, ...; past Z
    they continue A1, B1, ...).
    """
    keys = [rhyme_key(end_word(ln)) for ln in _validate_lines(lines)]
    labels, scheme = {}, []
    for key in keys:
        if key not in labels:
            n = len(labels)
            labels[key] = chr(ord("A") + n % 26) + (str(n // 26) if n >= 26 else "")
        scheme.append(labels[key])
    return "".join(scheme)


def analyze_poem(lines):
    """Full analysis: scheme, end words, rhyme keys, rhyming line pairs."""
    cleaned = _validate_lines(lines)
    ends = [end_word(ln) for ln in cleaned]
    keys = [rhyme_key(w) for w in ends]
    pairs = [(i, j) for i in range(len(ends)) for j in range(i + 1, len(ends))
             if keys[i] == keys[j]]
    return {
        "scheme": rhyme_scheme(cleaned),
        "line_count": len(cleaned),
        "end_words": ends,
        "rhyme_keys": keys,
        "rhyming_pairs": pairs,
        "rhyming_line_fraction": (
            len({i for pair in pairs for i in pair}) / len(cleaned)),
    }
