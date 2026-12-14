"""RIBES - Rank-based Intuitive Bilingual Evaluation Score.

RIBES (Isozaki et al., 2010) was designed for language pairs with very
different word order (e.g. Japanese-English), where n-gram metrics
punish correct translations whose phrases are legitimately reordered.
Instead of n-gram overlap it asks: of the words the candidate shares
with the reference, are they in the same *relative order*?

Candidate words are aligned to reference positions (each candidate word
takes the earliest still-unused matching reference position), giving a
sequence of reference ranks in candidate order.  Kendall's tau rank
correlation of that sequence measures order agreement:

    tau = (concordant pairs - discordant pairs) / all pairs

normalised here to ``(tau + 1) / 2`` so it lies in ``[0, 1]`` (1 = same
order, 0 = exactly reversed).  The final score multiplies that by
unigram precision (matched words / candidate words, so unmatched words
still hurt) and a BLEU-style brevity penalty:

    RIBES = BP * precision * (tau + 1) / 2
    BP    = 1 if candidate_len >= reference_len
            else exp(1 - reference_len / candidate_len)

Scores lie in ``[0, 1]``; 1.0 is an exact match, 0.0 means no shared
words or a fully reversed word order.  With fewer than two matched
words there is no order to correlate, so the tau factor is 1 when one
word matches (precision and BP still apply) and the score is 0 when
nothing matches.  Tokens are lower-cased, split on whitespace.
Standard library only.
"""

import math

__all__ = ["sentence_ribes", "corpus_ribes", "kendall_tau", "tokenize"]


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


def kendall_tau(ranks):
    """Kendall's tau of a rank sequence against its sorted order, in [-1, 1].

    ``ranks`` are the reference positions of matched words in candidate
    order; tau is 1 when they are strictly increasing (same order as the
    reference) and -1 when strictly decreasing (reversed).  Fewer than
    two ranks have no pairs to compare and return 1.0 by convention.
    """
    if not isinstance(ranks, (list, tuple)):
        raise ValueError("ranks must be a list of numbers")
    if any(not isinstance(r, (int, float)) or isinstance(r, bool) for r in ranks):
        raise ValueError("ranks must contain only numbers")
    concordant = discordant = 0
    for i in range(len(ranks)):
        for j in range(i + 1, len(ranks)):
            if ranks[i] < ranks[j]:
                concordant += 1
            elif ranks[i] > ranks[j]:
                discordant += 1
    if concordant + discordant == 0:
        return 1.0
    return (concordant - discordant) / (concordant + discordant)


def _matched_ranks(candidate_tokens, reference_tokens):
    """Reference positions of matched candidate words, in candidate order."""
    unused = {}
    for position, word in enumerate(reference_tokens):
        unused.setdefault(word, []).append(position)
    ranks = []
    for word in candidate_tokens:
        positions = unused.get(word)
        if positions:
            ranks.append(positions.pop(0))
    return ranks


def sentence_ribes(candidate, reference):
    """RIBES of one candidate against one reference, in ``[0, 1]``."""
    _validate_text(candidate, "candidate")
    _validate_text(reference, "reference")
    cand_tokens = tokenize(candidate)
    ref_tokens = tokenize(reference)
    ranks = _matched_ranks(cand_tokens, ref_tokens)
    if not ranks:
        return 0.0
    precision = len(ranks) / len(cand_tokens)
    if len(cand_tokens) >= len(ref_tokens):
        brevity = 1.0
    else:
        brevity = math.exp(1.0 - len(ref_tokens) / len(cand_tokens))
    tau_factor = (kendall_tau(ranks) + 1.0) / 2.0
    return brevity * precision * tau_factor


def corpus_ribes(candidates, references):
    """Corpus RIBES: macro-average of the sentence RIBES scores.

    RIBES is a sentence-level metric (rank correlation needs one
    sentence's word order), so the corpus score is the mean over pairs.
    """
    if not isinstance(candidates, (list, tuple)) \
            or not isinstance(references, (list, tuple)):
        raise ValueError("candidates and references must be lists of strings")
    if len(candidates) != len(references):
        raise ValueError(
            f"candidates and references must have equal length, got "
            f"{len(candidates)} and {len(references)}")
    if not candidates:
        raise ValueError("corpus must contain at least one sentence pair")
    scores = [sentence_ribes(c, r) for c, r in zip(candidates, references)]
    return sum(scores) / len(scores)
