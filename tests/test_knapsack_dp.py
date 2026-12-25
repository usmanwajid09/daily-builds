"""Tests for knapsack_dp."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from knapsack_dp.knapsack_dp import (fractional_knapsack, knapsack_01,
                                       unbounded_knapsack)


def test_01_classic():
    best, chosen = knapsack_01([1, 3, 4, 5], [1, 4, 5, 7], 7)
    assert best == 9 and chosen == [1, 2]


def test_01_nothing_fits():
    assert knapsack_01([10], [5], 3) == (0, [])


def test_01_zero_capacity():
    assert knapsack_01([1, 2], [3, 4], 0) == (0, [])


def test_01_zero_weight_item_taken():
    best, chosen = knapsack_01([0, 2], [5, 3], 2)
    assert best == 8 and chosen == [0, 1]


def test_01_empty():
    assert knapsack_01([], [], 10) == (0, [])


def test_01_chosen_weight_within_capacity():
    w, v = [2, 3, 4, 5, 9], [3, 4, 8, 8, 10]
    best, chosen = knapsack_01(w, v, 11)
    assert sum(w[i] for i in chosen) <= 11
    assert sum(v[i] for i in chosen) == best


def test_unbounded():
    best, counts = unbounded_knapsack([1, 3, 4], [1, 4, 5], 7)
    assert best == 9  # 3+4 weights -> 4+5 value (or 3+3+1)
    assert sum(c * w for c, w in zip(counts, [1, 3, 4])) <= 7


def test_unbounded_repeats_best_density():
    best, counts = unbounded_knapsack([2, 3], [3, 4], 6)
    assert best == 9 and counts == [3, 0]


def test_unbounded_zero_weight_raises():
    with pytest.raises(ValueError):
        unbounded_knapsack([0], [5], 10)


def test_fractional():
    best, frac = fractional_knapsack([10, 20, 30], [60, 100, 120], 50)
    assert best == pytest.approx(240.0)
    assert frac == [1.0, 1.0, pytest.approx(2 / 3)]


def test_fractional_bounds_01():
    w, v = [4, 2, 3, 2, 1, 2], [9, 6, 7, 8, 3, 5]
    assert fractional_knapsack(w, v, 8)[0] >= knapsack_01(w, v, 8)[0]


def test_validation():
    with pytest.raises(ValueError):
        knapsack_01([1], [1, 2], 5)
    with pytest.raises(ValueError):
        knapsack_01([-1], [1], 5)
    with pytest.raises(ValueError):
        knapsack_01([1], [1], -5)
    with pytest.raises(ValueError):
        knapsack_01([1.5], [1], 5)
