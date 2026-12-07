"""Bigram collocation finder scored by PMI, chi-square and log-likelihood.

Given a corpus (raw text or a token list), every adjacent word pair is
scored three standard ways (Manning & Schutze): pointwise mutual
information, Pearson's chi-square on the 2x2 contingency table, and
the log-likelihood ratio G^2. Stopwords can be filtered out first.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = frozenset(
    "a an the and or but if of at by for with to in on is are was were be "
    "been it its this that these those i you he she we they as from".split()
)
MEASURES = ("pmi", "chi_square", "log_likelihood")


@dataclass(frozen=True)
class Collocation:
    bigram: tuple[str, str]
    count: int
    pmi: float
    chi_square: float
    log_likelihood: float


def tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    return re.findall(r"[a-z']+", text.lower())


def _scores(cxy: int, cx: int, cy: int, n: int) -> tuple[float, float, float]:
    pmi = math.log2(cxy * n / (cx * cy))
    # 2x2 table: [[cxy, cx-cxy], [cy-cxy, n-cx-cy+cxy]]
    table = [cxy, cx - cxy, cy - cxy, n - cx - cy + cxy]
    row = [table[0] + table[1], table[2] + table[3]]
    col = [table[0] + table[2], table[1] + table[3]]
    chi = 0.0
    llr = 0.0
    for i, observed in enumerate(table):
        expected = row[i // 2] * col[i % 2] / n
        if expected > 0:
            chi += (observed - expected) ** 2 / expected
            if observed > 0:
                llr += observed * math.log(observed / expected)
    return pmi, chi, 2.0 * llr


def find_collocations(corpus, min_count: int = 2, top_n: int = 10,
                      measure: str = "pmi", remove_stopwords: bool = True
                      ) -> list[Collocation]:
    """Rank bigrams in ``corpus`` (text or token list) by ``measure``."""
    if isinstance(corpus, str):
        tokens = tokenize(corpus)
    elif isinstance(corpus, (list, tuple)):
        if not all(isinstance(t, str) for t in corpus):
            raise TypeError("token list must contain only strings")
        tokens = [t.lower() for t in corpus]
    else:
        raise TypeError("corpus must be a string or a list/tuple of tokens")
    if not isinstance(min_count, int) or isinstance(min_count, bool) or min_count < 1:
        raise ValueError("min_count must be a positive integer")
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}")
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if len(tokens) < 2:
        raise ValueError("corpus must contain at least two (non-stopword) tokens")

    unigrams = Counter(tokens)
    bigrams = Counter(zip(tokens, tokens[1:]))
    n = len(tokens)
    results = []
    for (x, y), cxy in bigrams.items():
        if cxy < min_count:
            continue
        pmi, chi, llr = _scores(cxy, unigrams[x], unigrams[y], n)
        results.append(Collocation((x, y), cxy, pmi, chi, llr))
    results.sort(key=lambda c: (-getattr(c, measure), -c.count, c.bigram))
    return results[:top_n]
