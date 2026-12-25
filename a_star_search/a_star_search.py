"""A* pathfinding on a grid with obstacles.

The grid is a rectangular array-like of ``0`` (free) and ``1``
(obstacle); coordinates are ``(row, col)``.  Movement is 4-directional
(cost 1 per step) or 8-directional (diagonals cost ``sqrt(2)`` and may
not cut corners through obstacles).  Heuristics: ``"manhattan"``
(4-directional), ``"euclidean"`` (either), ``"octile"`` (exact for
8-directional empty grids) or ``"auto"`` (manhattan/octile by mode).
Manhattan with diagonal movement overestimates the true cost, so it
is rejected rather than silently returning suboptimal paths.

``a_star`` returns ``(path, cost)`` where ``path`` is a list of
``(row, col)`` tuples from start to goal inclusive; when no route
exists it returns ``(None, inf)``.  Invalid grids/coordinates raise
``ValueError`` with a clear message.
"""

from __future__ import annotations

import heapq
import itertools
import math

import numpy as np

__all__ = [
    "a_star",
    "grid_from_strings",
    "manhattan",
    "euclidean",
    "octile",
    "path_cost",
]

_HEURISTICS = ("auto", "manhattan", "euclidean", "octile")
_SQRT2 = math.sqrt(2.0)


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def octile(a, b):
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (_SQRT2 - 1.0) * min(dr, dc)


_HEURISTIC_FUNCS = {
    "manhattan": manhattan,
    "euclidean": euclidean,
    "octile": octile,
}


def _validate_grid(grid):
    if isinstance(grid, (str, bytes)):
        raise ValueError(
            "grid must be a 2-D array-like of 0/1 (use grid_from_strings "
            "for text maps)")
    try:
        arr = np.asarray(grid)
    except (TypeError, ValueError):
        raise ValueError("grid must be a rectangular 2-D array-like") from None
    if arr.ndim != 2:
        raise ValueError(f"grid must be 2-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("grid must not be empty")
    if arr.dtype == object:
        raise ValueError("grid cells must be 0 (free) or 1 (obstacle)")
    try:
        values = arr.astype(float)
    except (TypeError, ValueError):
        raise ValueError("grid cells must be 0 (free) or 1 (obstacle)") from None
    if not np.all(np.isfinite(values)):
        raise ValueError("grid cells must be 0 (free) or 1 (obstacle), no NaN/inf")
    bad = set(np.unique(values)) - {0.0, 1.0}
    if bad:
        raise ValueError(
            f"grid cells must be 0 (free) or 1 (obstacle), got {sorted(bad)}")
    return values.astype(int)


def _validate_point(point, name, shape, grid):
    if isinstance(point, (str, bytes)):
        raise ValueError(f"{name} must be a (row, col) pair, got {point!r}")
    try:
        coords = tuple(point)
    except TypeError:
        raise ValueError(f"{name} must be a (row, col) pair, got {point!r}") from None
    if len(coords) != 2:
        raise ValueError(f"{name} must be a (row, col) pair, got {point!r}")
    for axis, value in zip(("row", "col"), coords):
        if isinstance(value, bool) or not isinstance(
                value, (int, np.integer)):
            raise ValueError(
                f"{name} {axis} must be an integer, got {value!r}")
    row, col = int(coords[0]), int(coords[1])
    if not (0 <= row < shape[0] and 0 <= col < shape[1]):
        raise ValueError(
            f"{name} {(row, col)} is outside the {shape[0]}x{shape[1]} grid")
    if grid[row, col] == 1:
        raise ValueError(f"{name} {(row, col)} is inside an obstacle")
    return row, col


def grid_from_strings(rows):
    """Build a 0/1 grid from text rows: ``'.'`` free, ``'#'`` obstacle."""
    if isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("rows must be a non-empty list of strings")
    rows = list(rows)
    width = None
    grid = []
    for row in rows:
        if not isinstance(row, str) or not row:
            raise ValueError(f"each row must be a non-empty string, got {row!r}")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(
                f"all rows must have the same length ({width}), "
                f"got {len(row)} for {row!r}")
        bad = set(row) - {".", "#"}
        if bad:
            raise ValueError(
                f"rows may only contain '.' and '#', got {sorted(bad)} in {row!r}")
        grid.append([1 if ch == "#" else 0 for ch in row])
    return grid


def path_cost(path):
    """Total movement cost of a path (1 orthogonal, sqrt(2) diagonal)."""
    if path is None:
        return math.inf
    total = 0.0
    for a, b in zip(path, path[1:]):
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        if max(dr, dc) != 1:
            raise ValueError(f"path steps must be to adjacent cells, got {a} -> {b}")
        total += _SQRT2 if dr and dc else 1.0
    return total


def a_star(grid, start, goal, diagonal=False, heuristic="auto"):
    """Find the cheapest path from ``start`` to ``goal``.

    Returns ``(path, cost)``, or ``(None, inf)`` if the goal is
    unreachable.  ``diagonal=True`` allows 8-directional movement
    (no corner cutting); ``heuristic`` is ``"auto"`` (default),
    ``"manhattan"``, ``"euclidean"`` or ``"octile"``.
    """
    grid = _validate_grid(grid)
    start = _validate_point(start, "start", grid.shape, grid)
    goal = _validate_point(goal, "goal", grid.shape, grid)
    if not isinstance(diagonal, bool):
        raise ValueError(f"diagonal must be True or False, got {diagonal!r}")
    if heuristic not in _HEURISTICS:
        raise ValueError(
            f"heuristic must be one of {_HEURISTICS}, got {heuristic!r}")
    if heuristic == "auto":
        heuristic = "octile" if diagonal else "manhattan"
    if heuristic == "manhattan" and diagonal:
        raise ValueError(
            "manhattan heuristic overestimates with diagonal movement "
            "and can give suboptimal paths; use 'octile' or 'euclidean'")
    h = _HEURISTIC_FUNCS[heuristic]
    if start == goal:
        return [start], 0.0

    rows, cols = grid.shape
    counter = itertools.count()
    open_heap = [(h(start, goal), 0.0, next(counter), start)]
    g_score = {start: 0.0}
    came_from = {}
    closed = set()
    steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
    if diagonal:
        steps += [(-1, -1, _SQRT2), (-1, 1, _SQRT2),
                  (1, -1, _SQRT2), (1, 1, _SQRT2)]

    while open_heap:
        _, g, _, current = heapq.heappop(open_heap)
        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return path, g
        if current in closed:
            continue
        closed.add(current)
        r, c = current
        for dr, dc, step_cost in steps:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr, nc] == 1:
                continue
            if dr and dc and (grid[r + dr, c] == 1 or grid[r, c + dc] == 1):
                continue  # no cutting corners past obstacles
            neighbour = (nr, nc)
            tentative = g + step_cost
            if tentative < g_score.get(neighbour, math.inf) - 1e-12:
                g_score[neighbour] = tentative
                came_from[neighbour] = current
                heapq.heappush(
                    open_heap,
                    (tentative + h(neighbour, goal), tentative,
                     next(counter), neighbour))
    return None, math.inf
