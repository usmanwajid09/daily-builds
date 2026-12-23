"""Tests for n_queens_solver (known solution counts, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from n_queens_solver.n_queens_solver import (
    count_solutions,
    find_all,
    find_first,
    is_valid_solution,
    render_board,
    solve,
    validate_solution,
)


def test_known_counts_small():
    assert [count_solutions(n) for n in range(1, 8)] == \
        [1, 0, 0, 2, 10, 4, 40]


def test_known_count_eight_queens():
    assert count_solutions(8) == 92


def test_known_count_ten_queens():
    assert count_solutions(10) == 724


def test_find_first_four():
    assert find_first(4) == [1, 3, 0, 2]


def test_find_first_one_and_unsolvable():
    assert find_first(1) == [0]
    assert find_first(2) is None
    assert find_first(3) is None


def test_solve_alias():
    assert solve(8) == find_first(8)
    assert is_valid_solution(solve(8))


def test_find_all_matches_count():
    for n in (4, 5, 6, 7):
        solutions = find_all(n)
        assert len(solutions) == count_solutions(n)
        assert all(is_valid_solution(s) for s in solutions)


def test_find_all_solutions_are_distinct():
    solutions = find_all(8)
    assert len({tuple(s) for s in solutions}) == 92


def test_find_all_limit():
    assert len(find_all(8, limit=5)) == 5
    assert find_all(8, limit=1) == [find_first(8)]


def test_is_valid_solution_accepts_and_rejects():
    assert is_valid_solution([1, 3, 0, 2])
    assert not is_valid_solution([0, 1, 2, 3])      # diagonal
    assert not is_valid_solution([0, 0, 2, 3])      # shared column
    assert not is_valid_solution([0, 2, 1, 3])      # diagonal pair
    assert not is_valid_solution([])                # empty
    assert not is_valid_solution([0, 4])            # out of range
    assert not is_valid_solution("nope")            # wrong type


def test_validate_solution_raises_with_reason():
    with pytest.raises(ValueError, match="column"):
        validate_solution([1, 1, 0, 2])
    with pytest.raises(ValueError, match="diagonal"):
        validate_solution([0, 1, 2, 3])
    with pytest.raises(ValueError, match="outside"):
        validate_solution([0, 5])
    assert validate_solution([1, 3, 0, 2]) is True


def test_render_board():
    rendered = render_board([1, 3, 0, 2])
    assert rendered.splitlines() == [
        ". Q . .",
        ". . . Q",
        "Q . . .",
        ". . Q .",
    ]


def test_render_board_rejects_invalid():
    with pytest.raises(ValueError):
        render_board([0, 1, 2, 3])


def test_invalid_n_rejected():
    for bad in (0, -1, 16, 100):
        with pytest.raises(ValueError):
            count_solutions(bad)
    for bad in (4.0, "8", None, True):
        with pytest.raises(ValueError):
            find_first(bad)


def test_invalid_limit_rejected():
    for bad in (0, -3, 1.5, "5", True):
        with pytest.raises(ValueError):
            find_all(8, limit=bad)
