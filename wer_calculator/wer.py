"""Word Error Rate (WER) with Levenshtein alignment.

WER = (substitutions + deletions + insertions) / reference words.
The alignment is recovered by backtracing the word-level edit-distance
table; ties are broken deterministically in favour of the diagonal
(match/substitution), then deletion, then insertion.  Inputs may be
strings (split on whitespace) or sequences of tokens; comparison is
case-sensitive.  WER can exceed 1.0 when there are many insertions.
"""

__all__ = ["wer", "alignment", "error_counts", "wer_details", "tokenize"]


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


def _prepare(reference, hypothesis):
    ref = tokenize(reference)
    hyp = tokenize(hypothesis)
    if not ref:
        raise ValueError("reference must contain at least one token")
    return ref, hyp


def _distance_table(ref, hyp):
    table = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(1, len(ref) + 1):
        table[i][0] = i
    for j in range(1, len(hyp) + 1):
        table[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            table[i][j] = min(
                table[i - 1][j - 1] + cost,   # match / substitution
                table[i - 1][j] + 1,          # deletion
                table[i][j - 1] + 1,          # insertion
            )
    return table


def alignment(reference, hypothesis):
    """Optimal word alignment as a list of ``(op, ref_tok, hyp_tok)``.

    ``op`` is one of ``"match"``, ``"substitution"``, ``"deletion"``
    (ref token missing from the hypothesis, ``hyp_tok is None``) or
    ``"insertion"`` (extra hypothesis token, ``ref_tok is None``).
    """
    ref, hyp = _prepare(reference, hypothesis)
    table = _distance_table(ref, hyp)
    ops = []
    i, j = len(ref), len(hyp)
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            if table[i][j] == table[i - 1][j - 1] + cost:
                op = "match" if cost == 0 else "substitution"
                ops.append((op, ref[i - 1], hyp[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and table[i][j] == table[i - 1][j] + 1:
            ops.append(("deletion", ref[i - 1], None))
            i -= 1
            continue
        ops.append(("insertion", None, hyp[j - 1]))
        j -= 1
    ops.reverse()
    return ops


def error_counts(reference, hypothesis):
    """Dict with substitution/deletion/insertion counts."""
    counts = {"substitutions": 0, "deletions": 0, "insertions": 0}
    for op, _, _ in alignment(reference, hypothesis):
        if op != "match":
            counts[op + "s"] += 1
    return counts


def wer_details(reference, hypothesis):
    """WER plus its components, as a dict."""
    ref, _ = _prepare(reference, hypothesis)
    counts = error_counts(reference, hypothesis)
    errors = sum(counts.values())
    return {
        "wer": errors / len(ref),
        "errors": errors,
        "reference_length": len(ref),
        **counts,
    }


def wer(reference, hypothesis):
    """Word Error Rate of *hypothesis* against *reference* (>= 0).

    An empty hypothesis scores 1.0 (every word deleted); an empty
    reference raises ``ValueError``.
    """
    return wer_details(reference, hypothesis)["wer"]
