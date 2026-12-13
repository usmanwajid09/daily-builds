"""chrF / chrF++ character n-gram F-score (Popovic, 2015 / 2017).

chrF compares a candidate translation with a reference at the character
level instead of the word level, which makes it robust for morphologically
rich languages and for candidates that get word forms *almost* right.

For each character n-gram order ``n = 1..char_order`` (default 6) let

    chrP_n = matched character n-grams / candidate character n-grams
    chrR_n = matched character n-grams / reference character n-grams

where matches are clipped by the reference counts (a candidate n-gram
cannot match more often than it occurs in the reference).  Precision and
recall are averaged over the orders that actually occur, and combined
with the F-beta measure (``beta=2`` by default, so recall counts four
times as much as precision):

    chrF = (1 + beta^2) * chrP * chrR / (beta^2 * chrP + chrR)

Whitespace is removed before character n-grams are extracted (as in
sacreBLEU), and matching is case-sensitive.  Setting ``word_order > 0``
adds word n-grams of orders ``1..word_order`` to the same average,
giving chrF++ (typically ``word_order=2``).

Scores lie in ``[0, 1]``; 1.0 means the candidate matches the reference
on every n-gram order, 0.0 means no character (or word) n-gram matches.
Standard library only.
"""

from collections import Counter

__all__ = ["sentence_chrf", "corpus_chrf", "char_ngrams", "word_ngrams"]


def _validate_text(text, name):
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string, got {type(text).__name__}")
    if not text.strip():
        raise ValueError(f"{name} must not be empty or whitespace-only")
    return text


def _validate_params(char_order, word_order, beta):
    if not isinstance(char_order, int) or isinstance(char_order, bool) \
            or char_order < 1:
        raise ValueError(f"char_order must be a positive integer, got {char_order!r}")
    if not isinstance(word_order, int) or isinstance(word_order, bool) \
            or word_order < 0:
        raise ValueError(
            f"word_order must be a non-negative integer, got {word_order!r}")
    if not isinstance(beta, (int, float)) or isinstance(beta, bool) or beta <= 0:
        raise ValueError(f"beta must be a positive number, got {beta!r}")


def char_ngrams(text, n):
    """Counter of character n-grams of ``text`` with whitespace removed."""
    _validate_text(text, "text")
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    stripped = "".join(text.split())
    return Counter(stripped[i:i + n] for i in range(len(stripped) - n + 1))


def word_ngrams(text, n):
    """Counter of word n-grams of ``text`` (whitespace tokenisation)."""
    _validate_text(text, "text")
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    tokens = text.split()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _counts(candidate, reference, char_order, word_order):
    """Per-order (matched, candidate_total, reference_total) triples."""
    triples = []
    for n in range(1, char_order + 1):
        cand = char_ngrams(candidate, n)
        ref = char_ngrams(reference, n)
        triples.append((sum((cand & ref).values()),
                        sum(cand.values()), sum(ref.values())))
    for n in range(1, word_order + 1):
        cand = word_ngrams(candidate, n)
        ref = word_ngrams(reference, n)
        triples.append((sum((cand & ref).values()),
                        sum(cand.values()), sum(ref.values())))
    return triples


def _f_beta(triples, beta):
    """Average precision/recall over usable orders, then F-beta."""
    precisions, recalls = [], []
    for matched, cand_total, ref_total in triples:
        if cand_total == 0 or ref_total == 0:
            continue  # order longer than one of the texts: nothing to score
        precisions.append(matched / cand_total)
        recalls.append(matched / ref_total)
    if not precisions:
        return 0.0
    precision = sum(precisions) / len(precisions)
    recall = sum(recalls) / len(recalls)
    if precision == 0.0 or recall == 0.0:
        return 0.0
    beta_sq = beta * beta
    return (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)


def sentence_chrf(candidate, reference, char_order=6, word_order=0, beta=2.0):
    """chrF score of one candidate against one reference, in ``[0, 1]``.

    ``word_order=2`` gives chrF++ (character n-grams up to ``char_order``
    plus word unigrams and bigrams in the same average).
    """
    _validate_text(candidate, "candidate")
    _validate_text(reference, "reference")
    _validate_params(char_order, word_order, beta)
    return _f_beta(_counts(candidate, reference, char_order, word_order), beta)


def corpus_chrf(candidates, references, char_order=6, word_order=0, beta=2.0):
    """Corpus chrF: n-gram counts are summed over all sentence pairs first.

    Aggregating counts before averaging precision/recall (rather than
    averaging sentence scores) weights longer sentences more, which is
    the standard corpus-level definition.
    """
    _validate_params(char_order, word_order, beta)
    if not isinstance(candidates, (list, tuple)) \
            or not isinstance(references, (list, tuple)):
        raise ValueError("candidates and references must be lists of strings")
    if len(candidates) != len(references):
        raise ValueError(
            f"candidates and references must have equal length, got "
            f"{len(candidates)} and {len(references)}")
    if not candidates:
        raise ValueError("corpus must contain at least one sentence pair")
    totals = [[0, 0, 0] for _ in range(char_order + word_order)]
    for candidate, reference in zip(candidates, references):
        _validate_text(candidate, "candidate")
        _validate_text(reference, "reference")
        for i, triple in enumerate(
                _counts(candidate, reference, char_order, word_order)):
            for j in range(3):
                totals[i][j] += triple[j]
    return _f_beta([tuple(t) for t in totals], beta)
