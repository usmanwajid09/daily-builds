"""METEOR metric for machine-translation / caption evaluation.

Exact-match unigram alignment only (no stemming or synonyms, unlike
full METEOR).  Each hypothesis token is greedily matched, in order, to
the earliest still-unmatched identical reference token.  From the
alignment::

    precision = matches / len(hypothesis)
    recall    = matches / len(reference)
    Fmean     = P*R / (alpha*P + (1-alpha)*R)     (alpha=0.9)
    penalty   = gamma * (chunks / matches) ** beta (gamma=0.5, beta=3)
    score     = Fmean * (1 - penalty)

``chunks`` is the number of contiguous matched runs when the matched
pairs are read in hypothesis order, so word-order scrambling is
penalised.  Inputs may be strings (split on whitespace) or sequences
of tokens; comparison is case-sensitive.
"""

__all__ = ["meteor", "meteor_details", "corpus_meteor", "tokenize"]


def tokenize(text):
    """Tokens of *text*: whitespace split for str, list() otherwise."""
    if isinstance(text, str):
        return text.split()
    try:
        tokens = list(text)
    except TypeError:
        raise TypeError("text must be a string or a sequence of tokens")
    for tok in tokens:
        if not isinstance(tok, str):
            raise TypeError("every token must be a string")
    return tokens


def _check_params(alpha, gamma, beta):
    for name, value in (("alpha", alpha), ("gamma", gamma)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1, got {value}")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        raise TypeError("beta must be a number")
    if beta <= 0:
        raise ValueError(f"beta must be positive, got {beta}")


def _align(reference, hypothesis):
    """Greedy exact-match alignment: list of (hyp_index, ref_index)."""
    unmatched = {}
    for j, tok in enumerate(reference):
        unmatched.setdefault(tok, []).append(j)
    pairs = []
    for i, tok in enumerate(hypothesis):
        bucket = unmatched.get(tok)
        if bucket:
            pairs.append((i, bucket.pop(0)))
    return pairs


def _chunks(pairs):
    if not pairs:
        return 0
    chunks = 1
    for (_, prev_ref), (_, ref) in zip(pairs, pairs[1:]):
        if ref != prev_ref + 1:
            chunks += 1
    return chunks


def meteor_details(reference, hypothesis, alpha=0.9, gamma=0.5, beta=3):
    """METEOR score plus its components, as a dict."""
    _check_params(alpha, gamma, beta)
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    if not ref:
        raise ValueError("reference must contain at least one token")
    pairs = _align(ref, hyp)
    matches = len(pairs)
    precision = matches / len(hyp) if hyp else 0.0
    recall = matches / len(ref)
    if matches == 0:
        fmean = penalty = score = 0.0
    else:
        fmean = precision * recall / (alpha * precision
                                      + (1 - alpha) * recall)
        penalty = gamma * (_chunks(pairs) / matches) ** beta
        score = fmean * (1 - penalty)
    return {
        "score": score,
        "precision": precision,
        "recall": recall,
        "fmean": fmean,
        "penalty": penalty,
        "matches": matches,
        "chunks": _chunks(pairs),
        "reference_length": len(ref),
        "hypothesis_length": len(hyp),
    }


def meteor(reference, hypothesis, alpha=0.9, gamma=0.5, beta=3):
    """METEOR score of *hypothesis* against *reference*, in [0, 1].

    An empty hypothesis scores 0.0; an empty reference raises
    ``ValueError``.
    """
    return meteor_details(reference, hypothesis, alpha, gamma, beta)["score"]


def corpus_meteor(references, hypotheses, alpha=0.9, gamma=0.5, beta=3):
    """Mean sentence-level METEOR over paired references/hypotheses."""
    references = list(references)
    hypotheses = list(hypotheses)
    if not references:
        raise ValueError("references must not be empty")
    if len(references) != len(hypotheses):
        raise ValueError(
            f"references and hypotheses must have equal length, got "
            f"{len(references)} and {len(hypotheses)}")
    scores = [meteor(ref, hyp, alpha, gamma, beta)
              for ref, hyp in zip(references, hypotheses)]
    return sum(scores) / len(scores)
