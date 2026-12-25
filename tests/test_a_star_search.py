"""Tests for a_star_search (optimal paths, heuristics, validation)."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from a_star_search.a_star_search import (
    a_star,
    euclidean,
    grid_from_strings,
    manhattan,
    octile,
    path_cost,
)

MAZE = grid_from_strings([
    "........",
    ".####...",
    "....#.#.",
    ".##.#.#.",
    "...#....",
    ".####.#.",
    "........",
])


def assert_valid_path(grid, path, start, goal, diagonal=False):
    assert path[0] == start and path[-1] == goal
    assert len(set(path)) == len(path)  # no revisits
    for r, c in path:
        assert grid[r][c] == 0
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        dr, dc = abs(r1 - r2), abs(c1 - c2)
        assert max(dr, dc) == 1 and (dr, dc) != (0, 0)
        if not diagonal:
            assert dr + dc == 1


def test_straight_line_and_open_grid():
    path, cost = a_star([[0, 0, 0, 0]], (0, 0), (0, 3))
    assert path == [(0, 0), (0, 1), (0, 2), (0, 3)] and cost == 3.0
    grid = [[0] * 5 for _ in range(5)]
    path, cost = a_star(grid, (0, 0), (4, 4))
    assert cost == 8.0 and len(path) == 9


def test_detour_around_wall():
    grid = grid_from_strings([
        ".....",
        ".###.",
        ".....",
    ])
    path, cost = a_star(grid, (0, 0), (2, 4))
    assert cost == 6.0  # manhattan distance, wall forces no extra steps
    assert_valid_path(grid, path, (0, 0), (2, 4))
    # Wall spanning the middle row except one gap: must funnel through it.
    grid = grid_from_strings([
        ".....",
        "##.##",
        ".....",
    ])
    path, cost = a_star(grid, (0, 0), (2, 4))
    assert (1, 2) in path and cost == 6.0


def test_start_equals_goal():
    path, cost = a_star([[0, 1], [0, 0]], (1, 1), (1, 1))
    assert path == [(1, 1)] and cost == 0.0


def test_no_path_returns_none_inf():
    sealed = grid_from_strings(["...", "###", "..."])
    path, cost = a_star(sealed, (0, 0), (2, 2))
    assert path is None and cost == math.inf
    assert path_cost(None) == math.inf
    boxed = grid_from_strings([".#.", "###", ".#."])
    assert a_star(boxed, (0, 0), (0, 2))[0] is None


def test_diagonal_is_cheaper_and_exact_on_open_grid():
    grid = [[0] * 10 for _ in range(10)]
    path, cost = a_star(grid, (0, 0), (9, 9), diagonal=True)
    assert cost == pytest.approx(9 * math.sqrt(2))
    assert len(path) == 10
    _, cost4 = a_star(grid, (0, 0), (9, 9))
    assert cost < cost4
    path, cost = a_star(MAZE, (0, 0), (6, 7), diagonal=True)
    assert_valid_path(MAZE, path, (0, 0), (6, 7), diagonal=True)
    assert cost == pytest.approx(path_cost(path))
    assert cost < a_star(MAZE, (0, 0), (6, 7))[1]


def test_diagonal_cannot_cut_corners():
    # Both orthogonal neighbours blocked: the diagonal squeeze is illegal.
    assert a_star([[0, 1], [1, 0]], (0, 0), (1, 1), diagonal=True)[0] is None
    # One side blocked is still corner cutting.
    grid = [[0, 1, 0],
            [0, 0, 0]]
    path, cost = a_star(grid, (0, 0), (0, 2), diagonal=True)
    assert_valid_path(grid, path, (0, 0), (0, 2), diagonal=True)
    assert cost == 4.0  # both diagonals would cut the (0, 1) corner
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        if r1 != r2 and c1 != c2:
            assert grid[r2][c1] == 0 and grid[r1][c2] == 0


def test_heuristics_agree_on_optimal_cost():
    for heuristic in ("manhattan", "euclidean", "octile", "auto"):
        _, cost = a_star(MAZE, (0, 0), (6, 7), heuristic=heuristic)
        assert cost == pytest.approx(a_star(MAZE, (0, 0), (6, 7))[1])
    for heuristic in ("euclidean", "octile", "auto"):
        _, cost = a_star(MAZE, (0, 0), (6, 7), diagonal=True,
                         heuristic=heuristic)
        assert cost == pytest.approx(
            a_star(MAZE, (0, 0), (6, 7), diagonal=True)[1])


def test_heuristic_functions():
    assert manhattan((0, 0), (3, 4)) == 7
    assert euclidean((0, 0), (3, 4)) == 5.0
    assert octile((0, 0), (3, 4)) == pytest.approx(4 + (math.sqrt(2) - 1) * 3)
    assert octile((2, 2), (2, 2)) == 0


def test_grid_from_strings():
    assert grid_from_strings([".#", ".."]) == [[0, 1], [0, 0]]
    for bad in ([], "..", [""], ["..", "."], [".x"], [1, 2]):
        with pytest.raises(ValueError):
            grid_from_strings(bad)


def test_path_cost():
    assert path_cost([(0, 0)]) == 0.0
    assert path_cost([(0, 0), (0, 1), (1, 2)]) == pytest.approx(
        1 + math.sqrt(2))
    with pytest.raises(ValueError):
        path_cost([(0, 0), (0, 2)])


def test_numpy_and_bool_grids():
    grid = np.zeros((3, 3), dtype=int)
    grid[1, 1] = 1
    path, cost = a_star(grid, (0, 0), (2, 2))
    assert cost == 4.0
    path, cost = a_star([[False, True], [False, False]], (0, 0), (1, 1))
    assert cost == 2.0


def test_maze_path_is_valid_and_optimal_length():
    path, cost = a_star(MAZE, (0, 0), (6, 7))
    assert_valid_path(MAZE, path, (0, 0), (6, 7))
    assert cost == len(path) - 1 == path_cost(path)
    # Cost equals the manhattan lower bound (13), proving optimality.
    assert cost == manhattan((0, 0), (6, 7)) == 13.0


def test_invalid_grid():
    for bad in ([], [[0], [0, 0]], [[0, 2]], [[0, -1]], [[0, "x"]],
                [0, 1, 0], "...", [[float("nan")]]):
        with pytest.raises(ValueError):
            a_star(bad, (0, 0), (0, 0))


def test_invalid_points():
    grid = [[0, 1], [0, 0]]
    for bad_start, bad_goal in (
            ((-1, 0), (1, 1)), ((0, 0), (2, 0)), ((0, 1), (1, 1)),
            ((0, 0), (0, 1)), ((0,), (1, 1)), ((0.5, 0), (1, 1)),
            ("ab", (1, 1)), ((True, 0), (1, 1)), (None, (1, 1))):
        with pytest.raises(ValueError):
            a_star(grid, bad_start, bad_goal)


def test_invalid_options():
    grid = [[0, 0], [0, 0]]
    with pytest.raises(ValueError):
        a_star(grid, (0, 0), (1, 1), heuristic="chebyshev")
    with pytest.raises(ValueError):
        # Manhattan overestimates with diagonals -> rejected, not wrong.
        a_star(grid, (0, 0), (1, 1), diagonal=True, heuristic="manhattan")
    with pytest.raises(ValueError):
        a_star(grid, (0, 0), (1, 1), diagonal="yes")
