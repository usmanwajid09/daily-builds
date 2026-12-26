"""Longest increasing subsequence (LIS) in O(n log n).

The LIS of a sequence is the longest subsequence (same order, not
necessarily contiguous) whose values keep rising -- e.g. the longest
run of improving scores hidden inside a noisy series.  The naive
DP is O(n^2); this uses the patience-sorting method instead: keep
``tails[k]`` = the smallest possible last value of an increasing
subsequence of length ``k + 1`` seen so far.  Each new value either
extends the longest run or replaces the first tail >= it (binary
search), giving O(n log n).  Predecessor links reconstruct one
actual optimal subsequence, not just its length.

By default the subsequence must be *strictly* increasing; pass
``strict=False`` for non-decreasing (equal values may repeat).
"""

import bisect
import math

__all__ = ["lis_length", "lis_sequence"]


def _validate(sequence, strict):
    if not isinstance(strict, bool):
        raise ValueError(f"strict must be a bool, got {strict!r}")
    if sequence is None or isinstance(sequence, (str, bytes)):
        raise ValueError("sequence must be an iterable of numbers")
    try:
        values = list(sequence)
    except TypeError:
        raise ValueError("sequence must be an iterable of numbers") from None
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                f"sequence[{i}] must be a number, got {value!r}")
        if not math.isfinite(value):
            raise ValueError(
                f"sequence[{i}] must be finite, got {value!r}")
    return values


def _lis(values, strict):
    """Return indices of one LIS (patience sorting + predecessors)."""
    tails = []        # tails[k]: smallest tail value of a subseq len k+1
    tail_index = []   # index in `values` of that tail
    predecessor = [-1] * len(values)
    for i, value in enumerate(values):
        # strict: replace first tail >= value; non-decreasing: > value
        pos = (bisect.bisect_left(tails, value) if strict
               else bisect.bisect_right(tails, value))
        if pos == len(tails):
            tails.append(value)
            tail_index.append(i)
        else:
            tails[pos] = value
            tail_index[pos] = i
        if pos > 0:
            predecessor[i] = tail_index[pos - 1]
    if not tail_index:
        return []
    indices, i = [], tail_index[-1]
    while i != -1:
        indices.append(i)
        i = predecessor[i]
    return indices[::-1]


def lis_length(sequence, strict=True):
    """Return the length of the longest increasing subsequence."""
    return len(_lis(_validate(sequence, strict), strict))


def lis_sequence(sequence, strict=True):
    """Return one longest increasing subsequence as a list."""
    values = _validate(sequence, strict)
    return [values[i] for i in _lis(values, strict)]
