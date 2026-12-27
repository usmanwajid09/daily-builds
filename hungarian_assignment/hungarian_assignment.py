"""Hungarian algorithm for the assignment problem, from scratch.

Handles rectangular cost matrices: every member of the smaller side is
assigned to a distinct member of the larger side at minimum total cost.
Runs in O(n^2 * m) with the potentials method.
"""
from __future__ import annotations
import math


def _validate(cost):
    if not isinstance(cost, (list, tuple)) or not cost:
        raise ValueError("cost matrix must be a non-empty list of rows")
    width = None
    for row in cost:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("each row must be a non-empty list")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("cost matrix must be rectangular (ragged row found)")
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("all costs must be numbers")
            if not math.isfinite(value):
                raise ValueError("all costs must be finite")
    return len(cost), width


def _solve_rows_le_cols(a):
    """Assign each of n rows to a distinct column (requires n <= m)."""
    n, m = len(a), len(a[0])
    u = [0] * (n + 1)
    v = [0] * (m + 1)
    p = [0] * (m + 1)    # p[j] = row assigned to column j (1-indexed, 0 = none)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], math.inf, -1
            for j in range(1, m + 1):
                if not used[j]:
                    cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            p[j0] = p[way[j0]]
            j0 = way[j0]
    assignment = [None] * n
    for j in range(1, m + 1):
        if p[j]:
            assignment[p[j] - 1] = j - 1
    return assignment


def hungarian_assignment(cost_matrix):
    """Return (assignments, total_cost).

    assignments is a list of (row, col) pairs sorted by row, with
    min(rows, cols) entries; total_cost sums the chosen original costs.
    """
    n, m = _validate(cost_matrix)
    a = [list(row) for row in cost_matrix]
    lowest = min(min(row) for row in a)
    if lowest < 0:  # potentials method expects non-negative costs
        a = [[value - lowest for value in row] for row in a]
    if n <= m:
        cols = _solve_rows_le_cols(a)
        assignments = [(i, cols[i]) for i in range(n)]
    else:
        transposed = [list(col) for col in zip(*a)]
        rows = _solve_rows_le_cols(transposed)
        assignments = sorted((rows[j], j) for j in range(m))
    total = sum(cost_matrix[r][c] for r, c in assignments)
    return assignments, total


def assignment_cost(cost_matrix, assignments):
    """Total cost of a given list of (row, col) pairs, with validation."""
    n, m = _validate(cost_matrix)
    seen_rows, seen_cols, total = set(), set(), 0
    for pair in assignments:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("each assignment must be a (row, col) pair")
        r, c = pair
        if not (isinstance(r, int) and isinstance(c, int)) or not (0 <= r < n and 0 <= c < m):
            raise ValueError("assignment index out of range")
        if r in seen_rows or c in seen_cols:
            raise ValueError("rows and columns must each be used at most once")
        seen_rows.add(r); seen_cols.add(c)
        total += cost_matrix[r][c]
    return total


class HungarianAssignment:
    """Solve one cost matrix and keep the result."""

    def __init__(self, cost_matrix):
        self.cost_matrix = cost_matrix
        self.assignments, self.total_cost = hungarian_assignment(cost_matrix)
