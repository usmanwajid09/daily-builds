"""ROUGE scores (ROUGE-1, ROUGE-2, ROUGE-L) implemented from scratch.

ROUGE is the standard automatic metric for summarisation: it measures
how much of the reference summary a candidate summary recovers.
ROUGE-N counts overlapping n-grams (recall-oriented), while ROUGE-L
uses the longest common subsequence, which also rewards word order.

Only the standard library is used. Tokens are lower-cased and split on
whitespace. Every score is reported as precision, recall and F1, each
in [0, 1].
"""

from collections import Counter

__all__ = ["rouge_n", "rouge_l", "rouge_scores"]


def _tokenize(text):
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    tokens = text.lower().split()
    if not tokens:
        raise ValueError("text must contain at least one token")
    return tokens


def _ngram_counts(tokens, n):
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _overlap(candidate_counts, reference_counts):
    return sum(min(count, reference_counts[gram])
               for gram, count in candidate_counts.items())


def _precision_recall_f1(overlap, candidate_total, reference_total):
    """Precision/recall/F1 from an overlap count and the two totals."""
    precision = overlap / candidate_total if candidate_total else 0.0
    recall = overlap / reference_total if reference_total else 0.0
    if precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_n(candidate, reference, n=1):
    """ROUGE-N: overlap of n-grams between candidate and reference.

    Returns a dict with ``precision``, ``recall`` and ``f1``. Precision
    divides the overlap by the number of candidate n-grams, recall by
    the number of reference n-grams.
    """
    candidate_tokens = _tokenize(candidate)
    reference_tokens = _tokenize(reference)
    candidate_counts = _ngram_counts(candidate_tokens, n)
    reference_counts = _ngram_counts(reference_tokens, n)
    overlap = _overlap(candidate_counts, reference_counts)
    return _precision_recall_f1(overlap,
                                sum(candidate_counts.values()),
                                sum(reference_counts.values()))


def _lcs_length(a, b):
    """Length of the longest common subsequence of token lists a and b."""
    previous = [0] * (len(b) + 1)
    for i, token_a in enumerate(a, start=1):
        current = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(previous[j], current[j - 1])
        previous = current
    return previous[-1]


def rouge_l(candidate, reference):
    """ROUGE-L: longest-common-subsequence based precision/recall/F1."""
    candidate_tokens = _tokenize(candidate)
    reference_tokens = _tokenize(reference)
    lcs = _lcs_length(candidate_tokens, reference_tokens)
    return _precision_recall_f1(lcs, len(candidate_tokens),
                                len(reference_tokens))


def rouge_scores(candidate, reference):
    """All three scores at once: ``{"rouge-1": ..., "rouge-2": ..., "rouge-l": ...}``."""
    return {
        "rouge-1": rouge_n(candidate, reference, n=1),
        "rouge-2": rouge_n(candidate, reference, n=2),
        "rouge-l": rouge_l(candidate, reference),
    }
