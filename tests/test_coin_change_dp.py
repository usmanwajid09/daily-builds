"""Tests for coin_change_dp (fewest coins, counting ways, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from coin_change_dp.coin_change_dp import count_ways, min_coin_change


def test_greedy_failure_case():
    # Greedy: 4+1+1 (3 coins). Optimal: 3+3 (2 coins).
    assert min_coin_change([1, 3, 4], 6) == (2, [3, 3])


def test_us_coins():
    assert min_coin_change([1, 5, 10, 25], 63) == (6, [25, 25, 10, 1, 1, 1])


def test_exact_single_coin():
    assert min_coin_change([1, 5, 10], 10) == (1, [10])


def test_amount_zero():
    assert min_coin_change([1, 5], 0) == (0, [])
    assert count_ways([1, 5], 0) == 1


def test_impossible_amount():
    assert min_coin_change([2, 4], 7) == (None, [])
    assert count_ways([2, 4], 7) == 0


def test_coins_used_sum_to_amount():
    for coins, amount in [([1, 2, 5], 11), ([3, 7, 11], 29), ([1], 17)]:
        count, used = min_coin_change(coins, amount)
        assert sum(used) == amount and len(used) == count
        assert used == sorted(used, reverse=True)


def test_duplicate_and_unsorted_denominations():
    assert min_coin_change([4, 1, 3, 3, 1], 6) == (2, [3, 3])
    assert count_ways([5, 2, 5], 7) == count_ways([2, 5], 7)


def test_count_ways_known_values():
    assert count_ways([2, 5, 3, 6], 10) == 5
    assert count_ways([1, 5, 10, 25], 100) == 242
    assert count_ways([1, 2], 3) == 2  # 1+1+1, 1+2 (order ignored)


def test_large_amount():
    count, used = min_coin_change([1, 5, 10, 25], 999)
    assert sum(used) == 999 and count == len(used)


def test_invalid_coins_raise():
    with pytest.raises(ValueError):
        min_coin_change([], 5)
    with pytest.raises(ValueError):
        min_coin_change([0, 1], 5)
    with pytest.raises(ValueError):
        min_coin_change([-1, 2], 5)
    with pytest.raises(ValueError):
        min_coin_change([1.5, 2], 5)
    with pytest.raises(ValueError):
        min_coin_change(None, 5)


def test_invalid_amount_raises():
    with pytest.raises(ValueError):
        min_coin_change([1, 2], -3)
    with pytest.raises(ValueError):
        count_ways([1, 2], 2.5)
    with pytest.raises(ValueError):
        count_ways([1, 2], True)
