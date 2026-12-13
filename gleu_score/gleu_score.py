"""GLEU score (Wu et al., 2016, "Google's Neural Machine Translation").

GLEU is a sentence-level variant of BLEU designed to correlate better
with human judgement on single sentences.  For n-gram orders
``n = 1..max_n`` (default 4) it pools the clipped matching n-grams and
takes the worse of precision and recall:

    precision = sum_n matched_n / sum_n candidate_n
    recall    = sum_n matched_n / sum_n reference_n
    GLEU      = min(precision, recall)

where ``matched_n`` is clipped by the reference counts, exactly as in
BLEU.  Unlike BLEU there is no geometric mean (so one missing 4-gram
does not zero the score) and no separate brevity penalty - a too-short
candidate is punished through recall, a too-long one through precision.

Scores lie in ``[0, 1]``; 1.0 is an exact match, 0.0 means no n-gram
of any order matches.  Tokens are lower-cased and split on whitespace.
Standard library only.
"""

from collections import Counter

__all__ = ["sentence_gleu", "corpus_gleu", "precision_recall", "tokenize"]


def tokenize(text):
    """Lower-cased whitespace tokens of ``text``."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    return text.lower().split()


def _validate_text(text, name):
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string, got {type(text).__name__}")
    if not text.strip():
        raise ValueError(f"{name} must not be empty or whitespace-only")


def _validate_max_n(max_n):
    if not isinstance(max_n, int) or isinstance(max_n, bool) or max_n < 1:
        raise ValueError(f"max_n must be a positive integer, got {max_n!r}")


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _counts(candidate, reference, max_n):
    """Pooled (matched, candidate_total, reference_total) over n=1..max_n."""
    cand_tokens = tokenize(candidate)
    ref_tokens = tokenize(reference)
    matched = cand_total = ref_total = 0
    for n in range(1, max_n + 1):
        cand = _ngrams(cand_tokens, n)
        ref = _ngrams(ref_tokens, n)
        matched += sum((cand & ref).values())
        cand_total += sum(cand.values())
        ref_total += sum(ref.values())
    return matched, cand_total, ref_total


def precision_recall(candidate, reference, max_n=4):
    """Pooled n-gram ``(precision, recall)`` for one sentence pair."""
    _validate_text(candidate, "candidate")
    _validate_text(reference, "reference")
    _validate_max_n(max_n)
    matched, cand_total, ref_total = _counts(candidate, reference, max_n)
    precision = matched / cand_total if cand_total else 0.0
    recall = matched / ref_total if ref_total else 0.0
    return precision, recall


def sentence_gleu(candidate, reference, max_n=4):
    """GLEU of one candidate against one reference, in ``[0, 1]``."""
    precision, recall = precision_recall(candidate, reference, max_n)
    return min(precision, recall)


def corpus_gleu(candidates, references, max_n=4):
    """Corpus GLEU: pooled counts summed over all pairs, then min(P, R).

    Aggregating before taking the minimum weights longer sentences more
    than averaging sentence GLEU scores would.
    """
    _validate_max_n(max_n)
    if not isinstance(candidates, (list, tuple)) \
            or not isinstance(references, (list, tuple)):
        raise ValueError("candidates and references must be lists of strings")
    if len(candidates) != len(references):
        raise ValueError(
            f"candidates and references must have equal length, got "
            f"{len(candidates)} and {len(references)}")
    if not candidates:
        raise ValueError("corpus must contain at least one sentence pair")
    matched = cand_total = ref_total = 0
    for candidate, reference in zip(candidates, references):
        _validate_text(candidate, "candidate")
        _validate_text(reference, "reference")
        m, c, r = _counts(candidate, reference, max_n)
        matched += m
        cand_total += c
        ref_total += r
    precision = matched / cand_total if cand_total else 0.0
    recall = matched / ref_total if ref_total else 0.0
    return min(precision, recall)
