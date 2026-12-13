"""NIST score (Doddington, 2002).

NIST is BLEU's information-weighted cousin: instead of counting every
matching n-gram equally, each n-gram is weighted by how *informative*
it is - how surprising its last word is given the words before it:

    Info(w1..wn) = log2( count(w1..w_{n-1}) / count(w1..wn) )
    Info(w1)     = log2( total_words / count(w1) )

so matching a rare, content-bearing phrase counts for more than
matching "of the".  For each order ``n = 1..max_n`` (default 5) the
information of the clipped matching candidate n-grams is divided by
the information of all candidate n-grams of that order, the ratios are
summed, and a brevity penalty is applied:

    NIST = BP * sum_n  matched_info_n / candidate_info_n
    BP   = exp(beta * ln^2(min(candidate_len / reference_len, 1)))

with ``beta`` chosen so BP = 0.5 when the candidate is two thirds of
the reference length (a gentler penalty curve than BLEU's).  Because
the per-order ratios are *summed*, not averaged, a perfect match
scores ``max_n`` (5.0 by default), not 1.0; 0.0 means nothing matched.

Information weights normally come from a large reference corpus; here
they are estimated from the supplied reference(s) as the negative log
of an add-alpha smoothed conditional probability,
``Info(w1..wn) = -log2((count(w1..wn) + alpha) /
(count(w1..w_{n-1}) + alpha * V))`` with ``alpha = 0.1`` and ``V`` the
reference vocabulary size (plus one for unseen words).  Smoothing keeps
weights finite and positive even when a prefix occurs only once - the
usual case for a single reference sentence - and gives candidate
n-grams unseen in the reference a large (surprising) weight in the
denominator.  Tokens are lower-cased and split on whitespace.
Standard library only.
"""

import math
from collections import Counter

__all__ = ["sentence_nist", "corpus_nist", "brevity_penalty", "tokenize"]

# beta such that BP = 0.5 when candidate_len / reference_len = 2/3.
_BETA = math.log(0.5) / (math.log(2.0 / 3.0) ** 2)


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


def brevity_penalty(candidate_len, reference_len):
    """NIST brevity penalty: 1 unless the candidate is too short."""
    for name, length in (("candidate_len", candidate_len),
                         ("reference_len", reference_len)):
        if not isinstance(length, (int, float)) or isinstance(length, bool) \
                or length <= 0:
            raise ValueError(f"{name} must be positive, got {length!r}")
    ratio = min(candidate_len / reference_len, 1.0)
    return math.exp(_BETA * math.log(ratio) ** 2)


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


_ALPHA = 0.1  # add-alpha smoothing for conditional probabilities


class _InfoWeights:
    """Information weights estimated from reference token lists."""

    def __init__(self, reference_token_lists, max_n):
        self.total_words = sum(len(t) for t in reference_token_lists)
        vocabulary = {word for tokens in reference_token_lists for word in tokens}
        self.vocab_size = len(vocabulary) + 1  # +1 for unseen words
        # counts[n] = Counter of n-grams over all references.
        self.counts = {n: Counter() for n in range(1, max_n + 1)}
        for tokens in reference_token_lists:
            for n in range(1, max_n + 1):
                self.counts[n].update(_ngrams(tokens, n))

    def info(self, ngram):
        """Smoothed information weight of one n-gram (a tuple), in bits."""
        n = len(ngram)
        if n == 1:
            probability = (self.counts[1][ngram] + _ALPHA) / (
                self.total_words + _ALPHA * self.vocab_size)
        else:
            prefix_count = self.counts[n - 1][ngram[:-1]]
            probability = (self.counts[n][ngram] + _ALPHA) / (
                prefix_count + _ALPHA * self.vocab_size)
        return -math.log2(probability)


def _score_pairs(pairs, max_n):
    """NIST over (candidate, reference) string pairs, counts pooled.

    Information weights come from all references in ``pairs``; the
    brevity penalty uses total candidate vs total reference length.
    For a single pair this is exactly sentence NIST.
    """
    cand_lists = [tokenize(c) for c, _ in pairs]
    ref_lists = [tokenize(r) for _, r in pairs]
    weights = _InfoWeights(ref_lists, max_n)
    total = 0.0
    for n in range(1, max_n + 1):
        matched_info = 0.0
        candidate_info = 0.0
        for cand_tokens, ref_tokens in zip(cand_lists, ref_lists):
            cand = _ngrams(cand_tokens, n)
            ref = _ngrams(ref_tokens, n)
            for ngram, count in cand.items():
                info = weights.info(ngram)
                candidate_info += info * count
                matched_info += info * min(count, ref[ngram])
        if candidate_info > 0:
            total += matched_info / candidate_info
    cand_len = sum(len(t) for t in cand_lists)
    ref_len = sum(len(t) for t in ref_lists)
    return brevity_penalty(cand_len, ref_len) * total


def sentence_nist(candidate, reference, max_n=5):
    """NIST of one candidate against one reference (perfect = ``max_n``)."""
    _validate_text(candidate, "candidate")
    _validate_text(reference, "reference")
    _validate_max_n(max_n)
    return _score_pairs([(candidate, reference)], max_n)


def corpus_nist(candidates, references, max_n=5):
    """Corpus NIST: information ratios pooled over all sentence pairs.

    Weights are estimated from every reference in the corpus (closer to
    the original corpus-statistic definition) and the brevity penalty
    uses the total lengths.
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
    for candidate in candidates:
        _validate_text(candidate, "candidate")
    for reference in references:
        _validate_text(reference, "reference")
    return _score_pairs(list(zip(candidates, references)), max_n)
