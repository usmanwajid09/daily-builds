"""Longest common subsequence (LCS) by dynamic programming.

The LCS of two sequences is the longest sequence that appears in
both in the same order (not necessarily contiguously) -- the core of
diff tools, version-control merges and DNA sequence comparison.
The classic DP fills an ``(m + 1) x (n + 1)`` table where
``table[i][j]`` is the LCS length of the first ``i`` and ``j``
elements: a match extends the diagonal by one, otherwise the best
of dropping an element from either side wins.  Backtracking through
the table reconstructs one optimal subsequence.

Inputs may be strings (result is a string) or lists/tuples of any
comparable items (result is a list).
"""

__all__ = ["lcs_length", "lcs_sequence", "lcs_table"]


def _validate(value, name):
    if value is None:
        raise ValueError(f"{name} must be a string, list or tuple, got None")
    if isinstance(value, (bytes, bytearray)):
        raise ValueError(f"{name} must be a string, list or tuple, not bytes")
    if isinstance(value, str):
        return value, True
    if isinstance(value, (list, tuple)):
        return list(value), False
    raise ValueError(
        f"{name} must be a string, list or tuple, got {type(value).__name__}")


def lcs_table(a, b):
    """Return the full DP table; ``table[i][j]`` = LCS length of
    ``a[:i]`` and ``b[:j]``.  Handy for teaching/debugging."""
    a, _ = _validate(a, "a")
    b, _ = _validate(b, "b")
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        row, prev = table[i], table[i - 1]
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                row[j] = prev[j - 1] + 1
            else:
                row[j] = prev[j] if prev[j] >= row[j - 1] else row[j - 1]
    return table


def lcs_length(a, b):
    """Return the length of the longest common subsequence of a and b."""
    return lcs_table(a, b)[-1][-1]


def lcs_sequence(a, b):
    """Return one longest common subsequence of a and b.

    A string when both inputs are strings, otherwise a list.
    Ties are broken deterministically (prefer skipping from ``a``).
    """
    a_items, a_is_str = _validate(a, "a")
    b_items, b_is_str = _validate(b, "b")
    table = lcs_table(a_items, b_items)
    i, j, picked = len(a_items), len(b_items), []
    while i > 0 and j > 0:
        if a_items[i - 1] == b_items[j - 1]:
            picked.append(a_items[i - 1])
            i, j = i - 1, j - 1
        elif table[i - 1][j] >= table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    picked.reverse()
    if a_is_str and b_is_str:
        return "".join(picked)
    return picked
