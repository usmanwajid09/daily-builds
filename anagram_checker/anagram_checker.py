"""Anagram checking, grouping, and near-anagram detection.

Two texts are anagrams when their letter multisets match; comparison
is case-insensitive and ignores spaces, punctuation, and digits, so
phrases work too ("Dormitory" / "dirty room").  Accented letters are
kept as-is (``é`` != ``e``) -- no Unicode folding is done.
"""

from collections import Counter


def _letters(text, name="text"):
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string, got {type(text).__name__}")
    letters = [c for c in text.lower() if c.isalpha()]
    if not letters:
        raise ValueError(f"{name} must contain at least one letter, got {text!r}")
    return letters


def _validate_words(words):
    if isinstance(words, str) or not isinstance(words, (list, tuple)):
        raise ValueError("words must be a list or tuple of strings")
    for w in words:
        _letters(w, "each word")
    return list(words)


def signature(text):
    """Letter-multiset signature: the letters sorted, e.g. 'listen' -> 'eilnst'."""
    return "".join(sorted(_letters(text)))


def is_anagram(text_a, text_b):
    """True if both texts use exactly the same letters (identical counts)."""
    return signature(text_a) == signature(text_b)


def letter_difference(text_a, text_b):
    """Letters that differ between the texts, as {'only_in_a': ..., 'only_in_b': ...}.

    Each value is the excess letters sorted; both empty iff anagrams.
    """
    count_a, count_b = Counter(_letters(text_a, "text_a")), Counter(_letters(text_b, "text_b"))
    return {
        "only_in_a": "".join(sorted((count_a - count_b).elements())),
        "only_in_b": "".join(sorted((count_b - count_a).elements())),
    }


def is_near_anagram(text_a, text_b):
    """True if the texts differ by exactly one letter.

    That means one substitution at equal length (``cat``/``bat``) or
    one insertion/deletion (``cat``/``cats``).  Exact anagrams and
    identical texts are not near-anagrams.
    """
    diff = letter_difference(text_a, text_b)
    excess_a, excess_b = len(diff["only_in_a"]), len(diff["only_in_b"])
    return (excess_a, excess_b) in ((1, 1), (1, 0), (0, 1))


def find_anagrams(word, words):
    """Words in ``words`` that are anagrams of ``word`` (itself excluded)."""
    target = signature(word)
    return [w for w in _validate_words(words)
            if w.lower() != word.strip().lower() and signature(w) == target]


def group_anagrams(words, min_group=2):
    """Group words by signature; return {signature: [words]} for big-enough groups.

    Original spelling/case is preserved and input order kept within a
    group.  ``min_group=1`` keeps singletons too.
    """
    if not isinstance(min_group, int) or isinstance(min_group, bool) or min_group < 1:
        raise ValueError(f"min_group must be a positive integer, got {min_group!r}")
    groups = {}
    for w in _validate_words(words):
        groups.setdefault(signature(w), []).append(w)
    return {sig: ws for sig, ws in groups.items() if len(ws) >= min_group}


def analyze(words):
    """Summarise a word list: anagram groups, largest group, coverage."""
    validated = _validate_words(words)
    if not validated:
        raise ValueError("words must not be empty")
    groups = group_anagrams(validated)
    grouped = sum(len(ws) for ws in groups.values())
    largest = max(groups.values(), key=len) if groups else []
    return {
        "word_count": len(validated),
        "group_count": len(groups),
        "groups": groups,
        "largest_group": largest,
        "grouped_fraction": grouped / len(validated),
    }
