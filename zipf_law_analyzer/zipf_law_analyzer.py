"""Zipf's law analysis of word frequencies in a text.

Zipf's law says the frequency of a word is roughly inversely proportional
to its rank: ``f(r) = C / r**s`` where ``r`` is the rank (1 = most
frequent), ``C`` a constant and ``s`` an exponent near 1 for natural
language.  On a log-log plot this is a straight line,
``log f = log C - s * log r``, so the exponent and goodness of fit come
from an ordinary least-squares line through (log rank, log frequency).

Ties in frequency are broken alphabetically so ranks are deterministic.
"""

import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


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
        if not tokens or any(not t for t in tokens):
            raise ValueError("token list must contain non-empty tokens")
        return tokens
    return tokenize(text)


def word_frequencies(text):
    """Return a ``Counter`` of word frequencies in *text*.

    *text* may be a string or a pre-tokenized list of tokens.
    """
    return Counter(_tokens_of(text))


def rank_frequency_table(text, top_n=None):
    """Words sorted by frequency (ties alphabetical) with 1-based ranks.

    Returns a list of dicts with ``rank``, ``word``, ``frequency`` and
    ``relative_frequency``.  *top_n* limits the table length.
    """
    if top_n is not None and (not isinstance(top_n, int)
                              or isinstance(top_n, bool) or top_n < 1):
        raise ValueError("top_n must be a positive integer or None")
    counts = word_frequencies(text)
    total = sum(counts.values())
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    if top_n is not None:
        ordered = ordered[:top_n]
    return [
        {"rank": rank, "word": word, "frequency": freq,
         "relative_frequency": freq / total}
        for rank, (word, freq) in enumerate(ordered, start=1)
    ]


def fit_zipf(text):
    """Fit ``log f = intercept + slope * log r`` by least squares.

    Returns a dict with ``slope``, ``exponent`` (= -slope, near 1 for
    natural text), ``intercept``, ``constant`` (= exp(intercept), the
    predicted frequency of the rank-1 word) and ``r_squared``.
    Needs at least two distinct words.
    """
    table = rank_frequency_table(text)
    if len(table) < 2:
        raise ValueError(
            "need at least two distinct words to fit Zipf's law")
    log_rank = np.log([row["rank"] for row in table], dtype=float)
    log_freq = np.log([row["frequency"] for row in table], dtype=float)

    slope, intercept = np.polyfit(log_rank, log_freq, 1)
    predicted = intercept + slope * log_rank
    ss_res = float(np.sum((log_freq - predicted) ** 2))
    ss_tot = float(np.sum((log_freq - log_freq.mean()) ** 2))
    # ss_tot is 0 only when every word has the same frequency; the fit is
    # then a flat line that matches exactly, so call R^2 perfect.
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "slope": float(slope),
        "exponent": float(-slope),
        "intercept": float(intercept),
        "constant": float(math.exp(intercept)),
        "r_squared": float(r_squared),
    }


def expected_frequency(rank, constant, exponent):
    """Zipf-predicted frequency ``constant / rank**exponent``."""
    if not isinstance(rank, (int, float)) or isinstance(rank, bool) \
            or rank < 1:
        raise ValueError("rank must be a number >= 1")
    if constant <= 0:
        raise ValueError("constant must be positive")
    return constant / float(rank) ** exponent


def hapax_ratio(text):
    """Fraction of distinct words that occur exactly once (hapax legomena)."""
    counts = word_frequencies(text)
    hapax = sum(1 for freq in counts.values() if freq == 1)
    return hapax / len(counts)


def analyze_zipf(text, top_n=10):
    """Full Zipf analysis: fit, ranked table with expected frequencies.

    Returns a dict with token/type counts, hapax statistics, the fit from
    :func:`fit_zipf`, and a ``table`` (top *top_n* rows) where each row
    also carries ``expected_frequency`` under the fitted law.
    """
    tokens = _tokens_of(text)
    fit = fit_zipf(tokens)
    counts = Counter(tokens)
    hapax = sum(1 for freq in counts.values() if freq == 1)

    table = rank_frequency_table(tokens, top_n=top_n)
    for row in table:
        row["expected_frequency"] = expected_frequency(
            row["rank"], fit["constant"], fit["exponent"])

    return {
        "total_tokens": len(tokens),
        "vocabulary_size": len(counts),
        "hapax_count": hapax,
        "hapax_ratio": hapax / len(counts),
        "slope": fit["slope"],
        "exponent": fit["exponent"],
        "intercept": fit["intercept"],
        "constant": fit["constant"],
        "r_squared": fit["r_squared"],
        "table": table,
    }
