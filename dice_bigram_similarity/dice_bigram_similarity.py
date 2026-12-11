"""Dice coefficient over character bigrams, from scratch.

The Sorensen-Dice similarity of two strings is computed from their
sets of adjacent character pairs (bigrams):

    dice(A, B) = 2 * |A intersect B| / (|A| + |B|)

It is 1.0 for identical bigram sets and 0.0 when no bigram is shared.
Unlike edit distance it ignores character order beyond adjacency, so
it is cheap and works well for fuzzy name / typo matching.
"""
from __future__ import annotations


def _check_text(value, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")


def bigrams(text, lowercase=True):
    """Return the set of character bigrams of ``text``.

    Whitespace is kept (so "ab cd" has the bigram "b "). Strings
    shorter than two characters have no bigrams.
    """
    _check_text(text, "text")
    if lowercase:
        text = text.lower()
    return {text[i:i + 2] for i in range(len(text) - 1)}


def dice_similarity(a, b, lowercase=True):
    """Dice bigram similarity of two strings, in [0, 1].

    Edge cases: two equal strings always score 1.0 (including ""
    and single characters, which have no bigrams); a string with no
    bigrams against a different string scores 0.0.
    """
    _check_text(a, "a")
    _check_text(b, "b")
    left, right = bigrams(a, lowercase), bigrams(b, lowercase)
    if not left or not right:
        probe_a = a.lower() if lowercase else a
        probe_b = b.lower() if lowercase else b
        return 1.0 if probe_a == probe_b else 0.0
    return 2.0 * len(left & right) / (len(left) + len(right))


def dice_distance(a, b, lowercase=True):
    """Dice distance: ``1 - dice_similarity(a, b)``, in [0, 1]."""
    return 1.0 - dice_similarity(a, b, lowercase=lowercase)


def most_similar(query, candidates, top_k=3, lowercase=True):
    """Rank ``candidates`` by Dice similarity to ``query``.

    Returns a list of ``(candidate, score)`` pairs, best first;
    ties keep their original order. ``top_k=None`` returns all.
    """
    _check_text(query, "query")
    if isinstance(candidates, str) or not hasattr(candidates, "__iter__"):
        raise TypeError("candidates must be an iterable of strings")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("candidates must not be empty")
    for cand in candidates:
        _check_text(cand, "candidate")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an int or None")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
    scored = [(cand, dice_similarity(query, cand, lowercase=lowercase))
              for cand in candidates]
    # Stable sort by descending score keeps original order on ties.
    scored.sort(key=lambda pair: -pair[1])
    return scored if top_k is None else scored[:top_k]
