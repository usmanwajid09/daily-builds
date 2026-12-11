"""q-gram profile similarity / distance, from scratch.

A string's q-gram profile is the multiset (Counter) of its length-q
substrings. With padding, ``q - 1`` pad characters are added on both
sides so the first and last characters appear in as many q-grams as
interior ones (Ukkonen's convention).

Distance is the L1 difference of the two profiles; similarity
normalises it into [0, 1]:

    sim = 1 - sum_g |count_a(g) - count_b(g)| / (total_a + total_b)
"""
from __future__ import annotations

from collections import Counter


def _validate(text, q, pad_char):
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if isinstance(q, bool) or not isinstance(q, int):
        raise TypeError("q must be an int")
    if q < 1:
        raise ValueError("q must be at least 1")
    if not isinstance(pad_char, str) or len(pad_char) != 1:
        raise ValueError("pad_char must be a single character")


def qgram_profile(text, q=2, pad=True, pad_char="#", lowercase=True):
    """Return the Counter of q-grams of ``text``.

    With ``pad=True`` the text is wrapped in ``q - 1`` copies of
    ``pad_char`` on each side first, so even a 1-character string
    has a non-empty profile for any q. Without padding, a string
    shorter than q has an empty profile.
    """
    _validate(text, q, pad_char)
    if lowercase:
        text = text.lower()
    if pad and q > 1:
        text = pad_char * (q - 1) + text + pad_char * (q - 1)
    return Counter(text[i:i + q] for i in range(len(text) - q + 1))


def qgram_distance(a, b, q=2, pad=True, pad_char="#", lowercase=True):
    """L1 distance between the q-gram profiles of ``a`` and ``b``.

    0 iff the profiles are identical; grows with every q-gram that
    must be added or removed to turn one profile into the other.
    """
    profile_a = qgram_profile(a, q, pad, pad_char, lowercase)
    profile_b = qgram_profile(b, q, pad, pad_char, lowercase)
    grams = set(profile_a) | set(profile_b)
    return sum(abs(profile_a[g] - profile_b[g]) for g in grams)


def qgram_similarity(a, b, q=2, pad=True, pad_char="#", lowercase=True):
    """Normalised q-gram similarity in [0, 1]; 1.0 iff profiles match.

    Two empty profiles (only possible unpadded, both strings shorter
    than q) score 1.0 if the strings are equal, else 0.0.
    """
    profile_a = qgram_profile(a, q, pad, pad_char, lowercase)
    profile_b = qgram_profile(b, q, pad, pad_char, lowercase)
    total = sum(profile_a.values()) + sum(profile_b.values())
    if total == 0:
        probe_a = a.lower() if lowercase else a
        probe_b = b.lower() if lowercase else b
        return 1.0 if probe_a == probe_b else 0.0
    grams = set(profile_a) | set(profile_b)
    diff = sum(abs(profile_a[g] - profile_b[g]) for g in grams)
    return 1.0 - diff / total


def most_similar(query, candidates, q=2, top_k=3, pad=True,
                 pad_char="#", lowercase=True):
    """Rank candidates by q-gram similarity to ``query`` (best first)."""
    if isinstance(candidates, str) or not hasattr(candidates, "__iter__"):
        raise TypeError("candidates must be an iterable of strings")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("candidates must not be empty")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an int or None")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
    scored = [(cand, qgram_similarity(query, cand, q=q, pad=pad,
                                       pad_char=pad_char,
                                       lowercase=lowercase))
              for cand in candidates]
    scored.sort(key=lambda pair: -pair[1])
    return scored if top_k is None else scored[:top_k]
