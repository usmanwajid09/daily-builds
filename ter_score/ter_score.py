"""TER - Translation Edit Rate (Snover et al., 2006).

TER measures how much editing a candidate translation needs to become
the reference:

    TER = (insertions + deletions + substitutions + shifts)
          / reference length in words

Insertions, deletions and substitutions are the word-level Levenshtein
edit distance.  A *shift* moves one contiguous block of candidate words
to a different position at a cost of 1, however long the block is - this
rewards candidates that have the right phrases in the wrong order, which
plain edit distance would punish word by word.  Shifts are found with
the standard greedy search: repeatedly try every block move, keep the
move that most reduces the remaining edit distance (it must save more
than its own cost of 1), and stop when no move helps.

Lower is better: 0.0 is a perfect match, 1.0 means roughly as many
edits as the reference has words, and scores above 1.0 are possible for
candidates much longer than the reference.  Tokens are lower-cased and
split on whitespace.  An empty candidate is allowed (it needs one
insertion per reference word, so TER = 1.0); an empty reference is not.
Standard library only.
"""

__all__ = ["sentence_ter", "corpus_ter", "edit_distance", "tokenize"]


def tokenize(text):
    """Lower-cased whitespace tokens of ``text``."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    return text.lower().split()


def _validate(candidate, reference):
    if not isinstance(candidate, str):
        raise ValueError(
            f"candidate must be a string, got {type(candidate).__name__}")
    if not isinstance(reference, str):
        raise ValueError(
            f"reference must be a string, got {type(reference).__name__}")
    if not reference.strip():
        raise ValueError("reference must not be empty or whitespace-only")


def edit_distance(candidate_tokens, reference_tokens):
    """Word-level Levenshtein distance (insert/delete/substitute, cost 1)."""
    for name, tokens in (("candidate_tokens", candidate_tokens),
                         ("reference_tokens", reference_tokens)):
        if not isinstance(tokens, (list, tuple)):
            raise ValueError(f"{name} must be a list of tokens")
    cand, ref = list(candidate_tokens), list(reference_tokens)
    # Dynamic programming over prefixes; previous row only.
    previous = list(range(len(ref) + 1))
    for i, cand_word in enumerate(cand, start=1):
        current = [i]
        for j, ref_word in enumerate(ref, start=1):
            current.append(min(
                previous[j] + 1,                       # deletion
                current[j - 1] + 1,                    # insertion
                previous[j - 1] + (cand_word != ref_word),  # match/substitute
            ))
        previous = current
    return previous[len(ref)]


def _best_shift(tokens, reference, current_distance):
    """Best single block move, or ``None`` if no move pays for itself.

    Returns ``(new_tokens, new_distance)`` for the move minimising the
    remaining edit distance, provided ``new_distance + 1`` (the shift
    itself costs one edit) beats ``current_distance``.
    """
    n = len(tokens)
    best_tokens, best_distance = None, current_distance - 1
    for start in range(n):
        for end in range(start + 1, n + 1):
            block = tokens[start:end]
            rest = tokens[:start] + tokens[end:]
            if not rest:
                continue  # moving the whole sentence changes nothing
            for insert_at in range(len(rest) + 1):
                if insert_at == start:
                    continue  # original position
                moved = rest[:insert_at] + block + rest[insert_at:]
                distance = edit_distance(moved, reference)
                if distance < best_distance:
                    best_tokens, best_distance = moved, distance
    if best_tokens is None:
        return None
    return best_tokens, best_distance


def _edit_count(candidate_tokens, reference_tokens, allow_shifts):
    """Total edits: greedy shifts (cost 1 each) + remaining edit distance."""
    tokens = list(candidate_tokens)
    distance = edit_distance(tokens, reference_tokens)
    shifts = 0
    if allow_shifts:
        # Each accepted shift strictly reduces total edits, so this
        # terminates; the cap is just a safety net for long inputs.
        for _ in range(len(tokens) + len(reference_tokens) + 1):
            result = _best_shift(tokens, reference_tokens, distance)
            if result is None:
                break
            tokens, distance = result
            shifts += 1
    return shifts + distance


def sentence_ter(candidate, reference, allow_shifts=True):
    """TER of one candidate against one reference (lower is better)."""
    _validate(candidate, reference)
    cand_tokens = tokenize(candidate)
    ref_tokens = tokenize(reference)
    edits = _edit_count(cand_tokens, ref_tokens, allow_shifts)
    return edits / len(ref_tokens)


def corpus_ter(candidates, references, allow_shifts=True):
    """Corpus TER: total edits over all pairs / total reference words.

    This is the standard corpus definition - it is *not* the mean of the
    sentence TERs, so longer references carry proportionally more weight.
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
    total_edits = 0
    total_ref_words = 0
    for candidate, reference in zip(candidates, references):
        _validate(candidate, reference)
        ref_tokens = tokenize(reference)
        total_edits += _edit_count(tokenize(candidate), ref_tokens, allow_shifts)
        total_ref_words += len(ref_tokens)
    return total_edits / total_ref_words
