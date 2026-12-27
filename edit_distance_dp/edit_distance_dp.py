"""Levenshtein edit distance via dynamic programming, from scratch.

Supports weighted insert/delete/substitute costs, reconstruction of one
optimal operation sequence, and a normalised similarity ratio.
"""
from __future__ import annotations


def _validate(a, b, insert_cost, delete_cost, substitute_cost):
    if not isinstance(a, str) or not isinstance(b, str):
        raise ValueError("both inputs must be strings")
    for name, cost in (("insert_cost", insert_cost),
                       ("delete_cost", delete_cost),
                       ("substitute_cost", substitute_cost)):
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            raise ValueError(f"{name} must be a number")
        if cost <= 0:
            raise ValueError(f"{name} must be positive")


def _dp_table(a, b, insert_cost, delete_cost, substitute_cost):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + delete_cost
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + insert_cost
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = dp[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else substitute_cost)
            dp[i][j] = min(sub,
                           dp[i - 1][j] + delete_cost,
                           dp[i][j - 1] + insert_cost)
    return dp


def edit_distance(a, b, insert_cost=1, delete_cost=1, substitute_cost=1):
    """Minimum cost to turn ``a`` into ``b``."""
    _validate(a, b, insert_cost, delete_cost, substitute_cost)
    return _dp_table(a, b, insert_cost, delete_cost, substitute_cost)[len(a)][len(b)]


def edit_operations(a, b, insert_cost=1, delete_cost=1, substitute_cost=1):
    """One optimal sequence of (op, char_in_a, char_in_b) tuples.

    op is one of 'keep', 'substitute', 'delete', 'insert'. The missing
    side of an insert/delete is None. Applying the ops to ``a`` yields ``b``.
    """
    _validate(a, b, insert_cost, delete_cost, substitute_cost)
    dp = _dp_table(a, b, insert_cost, delete_cost, substitute_cost)
    i, j, ops = len(a), len(b), []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("keep", a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + substitute_cost:
            ops.append(("substitute", a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + delete_cost:
            ops.append(("delete", a[i - 1], None)); i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + insert_cost:
            ops.append(("insert", None, b[j - 1])); j -= 1
        else:  # pragma: no cover - DP guarantees a predecessor matches
            raise RuntimeError("backtracking failed")
    return list(reversed(ops))


def similarity_ratio(a, b):
    """1.0 for identical strings, approaching 0.0 for unrelated ones."""
    _validate(a, b, 1, 1, 1)
    if not a and not b:
        return 1.0
    return 1.0 - edit_distance(a, b) / max(len(a), len(b))


class EditDistance:
    """Reusable calculator with fixed operation costs."""

    def __init__(self, insert_cost=1, delete_cost=1, substitute_cost=1):
        _validate("", "", insert_cost, delete_cost, substitute_cost)
        self.insert_cost = insert_cost
        self.delete_cost = delete_cost
        self.substitute_cost = substitute_cost

    def distance(self, a, b):
        return edit_distance(a, b, self.insert_cost, self.delete_cost, self.substitute_cost)

    def operations(self, a, b):
        return edit_operations(a, b, self.insert_cost, self.delete_cost, self.substitute_cost)
