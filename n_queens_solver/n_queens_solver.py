"""N-Queens solver using backtracking with bitmask pruning.

Place ``n`` queens on an ``n`` x ``n`` board so no two attack each
other (same row, column, or diagonal).  A solution is represented as
a list ``board`` where ``board[row]`` is the column of the queen in
that row, e.g. ``[1, 3, 0, 2]`` is a solution for ``n = 4``.

Counting uses the classic bitmask recursion (columns and both
diagonals tracked as bitsets), which counts the 92 solutions for
``n = 8`` and the 724 for ``n = 10`` almost instantly.  ``n`` is
capped at 15 because the solution count grows very fast beyond that.
"""

from __future__ import annotations

__all__ = [
    "count_solutions",
    "find_first",
    "find_all",
    "solve",
    "is_valid_solution",
    "validate_solution",
    "render_board",
]

_MAX_N = 15


def _validate_n(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"n must be an integer, got {n!r}")
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if n > _MAX_N:
        raise ValueError(
            f"n must be at most {_MAX_N} (solution count explodes), got {n}")
    return n


def count_solutions(n):
    """Return the number of distinct N-Queens solutions for ``n``.

    Known values: n=1 -> 1, n=4 -> 2, n=8 -> 92, n=10 -> 724.
    n=2 and n=3 have no solutions.
    """
    _validate_n(n)
    full = (1 << n) - 1
    count = 0

    def search(cols, diag_down, diag_up):
        nonlocal count
        if cols == full:
            count += 1
            return
        available = full & ~(cols | diag_down | diag_up)
        while available:
            bit = available & -available
            available ^= bit
            search(cols | bit,
                   ((diag_down | bit) << 1) & full,
                   (diag_up | bit) >> 1)

    search(0, 0, 0)
    return count


def find_all(n, limit=None):
    """Return solutions for ``n`` as a list of column-per-row lists.

    With ``limit`` set, stop after that many solutions (useful for
    large ``n`` where enumerating everything is expensive).
    """
    _validate_n(n)
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer or None, got {limit!r}")
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit}")
    solutions = []
    board = [-1] * n
    used_cols = set()
    used_diag_down = set()   # row - col
    used_diag_up = set()     # row + col

    def search(row):
        if limit is not None and len(solutions) >= limit:
            return
        if row == n:
            solutions.append(list(board))
            return
        for col in range(n):
            if (col in used_cols or (row - col) in used_diag_down
                    or (row + col) in used_diag_up):
                continue
            board[row] = col
            used_cols.add(col)
            used_diag_down.add(row - col)
            used_diag_up.add(row + col)
            search(row + 1)
            used_cols.discard(col)
            used_diag_down.discard(row - col)
            used_diag_up.discard(row + col)
            board[row] = -1

    search(0)
    return solutions


def find_first(n):
    """Return one solution for ``n``, or ``None`` if none exists."""
    solutions = find_all(n, limit=1)
    return solutions[0] if solutions else None


# Friendly alias.
solve = find_first


def validate_solution(board):
    """Raise ``ValueError`` unless ``board`` is a valid solution.

    ``board[row]`` must be the column of that row's queen, every
    column in range, all columns distinct, and no two queens on a
    shared diagonal.  Returns ``True`` when valid.
    """
    if not isinstance(board, (list, tuple)):
        raise ValueError(f"board must be a list of columns, got {board!r}")
    n = len(board)
    if n == 0:
        raise ValueError("board must not be empty")
    for row, col in enumerate(board):
        if isinstance(col, bool) or not isinstance(col, int):
            raise ValueError(
                f"board[{row}] must be an integer column, got {col!r}")
        if not 0 <= col < n:
            raise ValueError(
                f"board[{row}]={col} is outside the board (0..{n - 1})")
    if len(set(board)) != n:
        raise ValueError("two queens share a column")
    for r1 in range(n):
        for r2 in range(r1 + 1, n):
            if abs(board[r1] - board[r2]) == r2 - r1:
                raise ValueError(
                    f"queens in rows {r1} and {r2} share a diagonal")
    return True


def is_valid_solution(board):
    """Return ``True`` if ``board`` is a valid N-Queens solution."""
    try:
        return validate_solution(board)
    except ValueError:
        return False


def render_board(board):
    """Render ``board`` as text: ``Q`` for a queen, ``.`` for empty."""
    validate_solution(board)
    n = len(board)
    lines = []
    for row in range(n):
        lines.append(" ".join("Q" if board[row] == col else "."
                               for col in range(n)))
    return "\n".join(lines)
