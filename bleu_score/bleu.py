"""BLEU score (Bilingual Evaluation Understudy) implemented from scratch.

BLEU compares a candidate translation against one or more reference
translations using clipped n-gram precision (up to 4-grams by default)
combined with a brevity penalty that punishes candidates shorter than
the reference. Scores range from 0 (no overlap) to 1 (perfect match).

Only the standard library is used. Tokens are lower-cased and split on
whitespace, so ``"The cat"`` and ``"the cat"`` score identically.
"""

from collections import Counter
import math

__all__ = [
    "tokenize",
    "modified_precision",
    "brevity_penalty",
    "sentence_bleu",
    "corpus_bleu",
]

_DEFAULT_WEIGHTS = (0.25, 0.25, 0.25, 0.25)


def tokenize(text):
    """Split text into lower-cased whitespace tokens.

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if ``text`` is empty or only whitespace.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    tokens = text.lower().split()
    if not tokens:
        raise ValueError("text must contain at least one token")
    return tokens


def _ngrams(tokens, n):
    """Return a Counter of all n-grams (as tuples) in ``tokens``."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _validate_references(references):
    if not isinstance(references, (list, tuple)):
        raise TypeError("references must be a list or tuple of strings")
    if not references:
        raise ValueError("at least one reference translation is required")
    tokenised = [tokenize(ref) for ref in references]
    return tokenised


def _validate_weights(weights):
    if len(weights) == 0:
        raise ValueError("weights must not be empty")
    if any(w < 0 for w in weights):
        raise ValueError("weights must not be negative")
    if abs(sum(weights) - 1.0) > 1e-9:
        raise ValueError(f"weights must sum to 1.0, got {sum(weights)}")
    return tuple(weights)


def _effective_reference_length(candidate_len, references):
    """Length of the reference closest to the candidate (shortest on ties)."""
    return min((len(ref) for ref in references),
               key=lambda rlen: (abs(rlen - candidate_len), rlen))


def modified_precision(candidate_tokens, reference_tokens_list, n):
    """Clipped n-gram precision for one candidate against references.

    Each candidate n-gram counts at most as many times as it appears in
    any single reference (clipping), so repeating a correct word cannot
    inflate the score.
    """
    candidate_counts = _ngrams(candidate_tokens, n)
    total = sum(candidate_counts.values())
    if total == 0:
        return 0.0
    max_ref_counts = Counter()
    for ref_tokens in reference_tokens_list:
        for gram, count in _ngrams(ref_tokens, n).items():
            max_ref_counts[gram] = max(max_ref_counts[gram], count)
    clipped = sum(min(count, max_ref_counts[gram])
                  for gram, count in candidate_counts.items())
    return clipped / total


def brevity_penalty(candidate_len, reference_len):
    """Brevity penalty: 1 if the candidate is not shorter, else exp(1 - r/c).

    Raises:
        ValueError: if either length is negative.
    """
    if candidate_len < 0 or reference_len < 0:
        raise ValueError("lengths must not be negative")
    if candidate_len == 0:
        return 0.0
    if candidate_len > reference_len:
        return 1.0
    return math.exp(1 - reference_len / candidate_len)


def sentence_bleu(candidate, reference, weights=_DEFAULT_WEIGHTS):
    """BLEU score for a single candidate against one reference string.

    ``reference`` may also be a list of reference strings. Returns a
    float in [0, 1]; 0 when any weighted n-gram precision is 0.
    """
    candidate_tokens = tokenize(candidate)
    if isinstance(reference, str):
        references = [reference]
    else:
        references = reference
    reference_tokens_list = _validate_references(references)
    weights = _validate_weights(weights)

    precisions = [modified_precision(candidate_tokens, reference_tokens_list, n)
                  for n in range(1, len(weights) + 1)]
    if min(precisions) == 0.0:
        return 0.0
    log_score = sum(w * math.log(p) for w, p in zip(weights, precisions))
    ref_len = _effective_reference_length(len(candidate_tokens),
                                          reference_tokens_list)
    return brevity_penalty(len(candidate_tokens), ref_len) * math.exp(log_score)


def corpus_bleu(candidates, references_list, weights=_DEFAULT_WEIGHTS):
    """Corpus-level BLEU: n-gram counts are summed over all sentences.

    ``candidates`` is a list of candidate strings; ``references_list`` is
    a list of the same length, each element a reference string or a list
    of reference strings for that candidate.
    """
    if not isinstance(candidates, (list, tuple)) or not candidates:
        raise ValueError("candidates must be a non-empty list of strings")
    if len(candidates) != len(references_list):
        raise ValueError(
            f"candidates ({len(candidates)}) and references_list "
            f"({len(references_list)}) must have the same length")
    weights = _validate_weights(weights)

    total_candidate_len = 0
    total_reference_len = 0
    clipped_totals = [0] * len(weights)
    candidate_totals = [0] * len(weights)

    for candidate, references in zip(candidates, references_list):
        candidate_tokens = tokenize(candidate)
        if isinstance(references, str):
            references = [references]
        reference_tokens_list = _validate_references(references)
        total_candidate_len += len(candidate_tokens)
        total_reference_len += _effective_reference_length(
            len(candidate_tokens), reference_tokens_list)
        for i, n in enumerate(range(1, len(weights) + 1)):
            candidate_counts = _ngrams(candidate_tokens, n)
            candidate_totals[i] += sum(candidate_counts.values())
            max_ref_counts = Counter()
            for ref_tokens in reference_tokens_list:
                for gram, count in _ngrams(ref_tokens, n).items():
                    max_ref_counts[gram] = max(max_ref_counts[gram], count)
            clipped_totals[i] += sum(
                min(count, max_ref_counts[gram])
                for gram, count in candidate_counts.items())

    precisions = [c / t if t else 0.0
                  for c, t in zip(clipped_totals, candidate_totals)]
    if min(precisions) == 0.0:
        return 0.0
    log_score = sum(w * math.log(p) for w, p in zip(weights, precisions))
    bp = brevity_penalty(total_candidate_len, total_reference_len)
    return bp * math.exp(log_score)
