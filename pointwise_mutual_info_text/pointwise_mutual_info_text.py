"""Pointwise mutual information (PMI) collocation finder.

PMI measures how much more often two words occur together than chance
would predict::

    PMI(x, y) = log2( P(x, y) / (P(x) * P(y)) )

Probabilities are estimated from counts over the token total ``N``:
``P(x) = count(x)/N`` and ``P(x, y) = count(x, y)/N`` for adjacent
bigrams.  PMI favours rare-but-exclusive pairs, so a minimum bigram
count filter is provided, along with normalized PMI
``NPMI = PMI / -log2(P(x, y))``, which lies in [-1, 1]: 1 means the two
words only ever occur together, 0 means independence.
"""

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "to", "was", "were", "will", "with",
}


def tokenize(text):
    """Lowercase *text* and return its word tokens."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        raise ValueError("text contains no alphabetic words")
    return tokens


def _tokens_of(text):
    if isinstance(text, (list, tuple)):
        tokens = [str(t).lower() for t in text]
        if any(not t for t in tokens):
            raise ValueError("token list must contain non-empty tokens")
        return tokens
    return tokenize(text)


def count_unigrams(text):
    """Return a ``Counter`` of single-word frequencies."""
    return Counter(_tokens_of(text))


def count_bigrams(text):
    """Return a ``Counter`` of adjacent word-pair frequencies."""
    tokens = _tokens_of(text)
    if len(tokens) < 2:
        raise ValueError("need at least two tokens to form bigrams")
    return Counter(zip(tokens, tokens[1:]))


def _validate_counts(count_xy, count_x, count_y, total):
    for name, value in [("count_xy", count_xy), ("count_x", count_x),
                        ("count_y", count_y), ("total", total)]:
        if not isinstance(value, (int, float)) \
                or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} must be a positive number")
    if count_xy > min(count_x, count_y):
        raise ValueError(
            "count_xy cannot exceed either unigram count")
    if max(count_x, count_y) > total:
        raise ValueError("unigram counts cannot exceed the token total")


def pmi(count_xy, count_x, count_y, total):
    """PMI in bits from raw counts (see module docstring)."""
    _validate_counts(count_xy, count_x, count_y, total)
    p_xy = count_xy / total
    return math.log2(p_xy / ((count_x / total) * (count_y / total)))


def normalized_pmi(count_xy, count_x, count_y, total):
    """Normalized PMI in [-1, 1] from raw counts."""
    score = pmi(count_xy, count_x, count_y, total)
    return score / -math.log2(count_xy / total)


def find_collocations(text, min_count=2, top_n=20, sort_by="pmi",
                      exclude_stopwords=False):
    """Rank adjacent bigrams by PMI, NPMI, or raw count.

    Only bigrams occurring at least *min_count* times are considered.
    With *exclude_stopwords*, bigrams containing a stopword are dropped
    (counts still come from the full text).  Returns a list of dicts with
    ``bigram``, ``count``, ``pmi`` and ``npmi``, best first; ties break
    by higher count, then alphabetically.
    """
    if not isinstance(min_count, int) or isinstance(min_count, bool) \
            or min_count < 1:
        raise ValueError("min_count must be a positive integer")
    if not isinstance(top_n, int) or isinstance(top_n, bool) \
            or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    if sort_by not in ("pmi", "npmi", "count"):
        raise ValueError("sort_by must be 'pmi', 'npmi', or 'count'")

    tokens = _tokens_of(text)
    if len(tokens) < 2:
        raise ValueError("need at least two tokens to find collocations")
    unigrams = Counter(tokens)
    bigrams = Counter(zip(tokens, tokens[1:]))
    total = len(tokens)

    results = []
    for (x, y), count_xy in bigrams.items():
        if count_xy < min_count:
            continue
        if exclude_stopwords and (x in STOPWORDS or y in STOPWORDS):
            continue
        results.append({
            "bigram": (x, y),
            "count": count_xy,
            "pmi": pmi(count_xy, unigrams[x], unigrams[y], total),
            "npmi": normalized_pmi(count_xy, unigrams[x], unigrams[y],
                                   total),
        })

    key = {"pmi": "pmi", "npmi": "npmi", "count": "count"}[sort_by]
    results.sort(key=lambda r: (-r[key], -r["count"], r["bigram"]))
    return results[:top_n]
