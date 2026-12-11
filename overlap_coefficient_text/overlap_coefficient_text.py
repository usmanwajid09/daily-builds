"""Overlap coefficient over token sets, from scratch.

    overlap(A, B) = |A intersect B| / min(|A|, |B|)

Unlike Jaccard, the overlap coefficient is 1.0 whenever one set is a
subset of the other, however different their sizes. That makes it
the right measure for "is this short query / phrase contained in
that long document?" style search.
"""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TOKEN_RE_CASE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text, lowercase=True):
    """Split text into alphanumeric tokens (punctuation dropped)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if lowercase:
        return _TOKEN_RE.findall(text.lower())
    return _TOKEN_RE_CASE.findall(text)


def _token_set(value, name, lowercase):
    if isinstance(value, str):
        return set(tokenize(value, lowercase=lowercase))
    if hasattr(value, "__iter__"):
        tokens = list(value)
        for tok in tokens:
            if not isinstance(tok, str):
                raise TypeError(f"{name} tokens must be strings")
        if lowercase:
            tokens = [tok.lower() for tok in tokens]
        return set(tokens)
    raise TypeError(f"{name} must be a string or an iterable of tokens")


def overlap_coefficient(a, b, lowercase=True):
    """Overlap coefficient of two texts / token collections, in [0, 1].

    1.0 iff one token set contains the other. Two empty inputs score
    1.0; exactly one empty scores 0.0. Duplicate tokens are ignored
    (sets, not multisets).
    """
    set_a = _token_set(a, "a", lowercase)
    set_b = _token_set(b, "b", lowercase)
    if not set_a or not set_b:
        return 1.0 if not set_a and not set_b else 0.0
    return len(set_a & set_b) / min(len(set_a), len(set_b))


def containment(a, b, lowercase=True):
    """Fraction of ``a``'s tokens that appear in ``b``: |A∩B| / |A|.

    Asymmetric, unlike the overlap coefficient: containment(short,
    long) can be 1.0 while containment(long, short) is small. An
    empty ``a`` is vacuously contained and scores 1.0.
    """
    set_a = _token_set(a, "a", lowercase)
    set_b = _token_set(b, "b", lowercase)
    if not set_a:
        return 1.0
    return len(set_a & set_b) / len(set_a)


def is_contained(a, b, lowercase=True):
    """True iff every token of ``a`` appears in ``b``."""
    return containment(a, b, lowercase=lowercase) == 1.0


def jaccard(a, b, lowercase=True):
    """Jaccard similarity |A∩B| / |A∪B|, for comparison."""
    set_a = _token_set(a, "a", lowercase)
    set_b = _token_set(b, "b", lowercase)
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


def search(query, documents, top_k=3, lowercase=True):
    """Rank documents by overlap coefficient against ``query``.

    Returns ``[(index, document, score), ...]``, best first, ties in
    original order. ``top_k=None`` returns every document.
    """
    query_set = _token_set(query, "query", lowercase)
    if not query_set:
        raise ValueError("query must contain at least one token")
    if isinstance(documents, str) or not hasattr(documents, "__iter__"):
        raise TypeError("documents must be an iterable of strings/token lists")
    documents = list(documents)
    if not documents:
        raise ValueError("documents must not be empty")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an int or None")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
    scored = [(i, doc, overlap_coefficient(query_set, doc, lowercase=lowercase))
              for i, doc in enumerate(documents)]
    scored.sort(key=lambda item: -item[2])
    return scored if top_k is None else scored[:top_k]
