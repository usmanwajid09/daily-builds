"""Tests for fenwick_tree (prefix/range sums, find_kth, validation)."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from fenwick_tree.fenwick_tree import FenwickTree


def test_build_from_values():
    tree = FenwickTree([1, 2, 3, 4])
    assert len(tree) == 4
    assert tree.prefix_sum(0) == 1
    assert tree.prefix_sum(2) == 6
    assert tree.range_sum(1, 3) == 9
    assert tree.range_sum(0, 3) == tree.total() == 10
    assert tree.to_list() == [1, 2, 3, 4]


def test_build_from_size_is_zeros():
    tree = FenwickTree(5)
    assert tree.to_list() == [0] * 5
    assert tree.total() == 0
    tree.add(2, 7)
    assert tree.prefix_sum(1) == 0
    assert tree.prefix_sum(2) == 7
    assert tree[2] == 7


def test_add_update_set_getitem():
    tree = FenwickTree([10, 20, 30])
    tree.add(0, 5)
    tree.update(1, -5)
    tree.set(2, 100)
    assert tree.to_list() == [15, 15, 100]
    assert tree[0] == 15 and tree.total() == 130
    assert tree.range_sum(2, 2) == 100
    copied = tree.to_list()
    copied[0] = -999
    assert tree[0] == 15  # to_list is a copy


def test_random_operations_match_naive():
    rng = random.Random(42)
    values = [rng.randint(0, 20) for _ in range(50)]
    tree = FenwickTree(values)
    for _ in range(200):
        i = rng.randrange(50)
        delta = rng.randint(-5, 10)
        tree.add(i, delta)
        values[i] += delta
        left, right = sorted(rng.sample(range(50), 2))
        assert tree.range_sum(left, right) == sum(values[left:right + 1])
        assert tree.prefix_sum(right) == sum(values[:right + 1])
        assert tree.total() == sum(values)


def test_float_values():
    tree = FenwickTree([0.5, 1.25, 2.75])
    assert tree.total() == pytest.approx(4.5)
    tree.add(0, 0.5)
    assert tree.prefix_sum(1) == pytest.approx(2.25)


def test_find_kth_boundaries_and_zero_slots():
    tree = FenwickTree([3, 0, 5, 2, 7, 1, 0, 4])  # total 22
    assert tree.find_kth(1) == 0
    assert tree.find_kth(3) == 0
    assert tree.find_kth(4) == 2   # zero slot at index 1 is skipped
    assert tree.find_kth(8) == 2
    assert tree.find_kth(10) == 3
    assert tree.find_kth(22) == 7
    for k in range(1, 23):
        idx = tree.find_kth(k)
        assert tree.prefix_sum(idx) >= k
        assert idx == 0 or tree.prefix_sum(idx - 1) < k


def test_find_kth_after_updates_and_floats():
    tree = FenwickTree([1, 2, 3, 4])
    tree.add(0, 5)
    assert tree.find_kth(7) == 1
    tree.set(0, 0)
    assert tree.find_kth(1) == 1
    floats = FenwickTree([0.5, 0.5, 1.0])
    assert floats.find_kth(0.5) == 0
    assert floats.find_kth(0.75) == 1
    assert floats.find_kth(2.0) == 2


def test_find_kth_single_element():
    tree = FenwickTree([5])
    assert tree.find_kth(1) == 0
    assert tree.find_kth(5) == 0
    assert tree.prefix_sum(0) == tree.total() == 5


def test_large_tree():
    n = 100_000
    tree = FenwickTree(list(range(1, n + 1)))
    assert tree.total() == n * (n + 1) // 2
    assert tree.find_kth(1) == 0
    assert tree.find_kth(tree.total()) == n - 1
    tree.add(n - 1, 1)
    assert tree.range_sum(n - 2, n - 1) == (n - 1) + n + 1


def test_invalid_construction():
    for bad in (0, -3, True, [], "123", None, 2.5,
                [1, "x"], [1, float("nan")], [float("inf")], [True, 1]):
        with pytest.raises(ValueError):
            FenwickTree(bad)


def test_invalid_indices():
    tree = FenwickTree([1, 2, 3])
    for bad in (-1, 3, 100, 1.0, "0", True, None):
        with pytest.raises(ValueError):
            tree.add(bad, 1)
        with pytest.raises(ValueError):
            tree.prefix_sum(bad)
        with pytest.raises(ValueError):
            tree[bad]


def test_invalid_range_and_delta():
    tree = FenwickTree([1, 2, 3])
    with pytest.raises(ValueError):
        tree.range_sum(2, 1)
    with pytest.raises(ValueError):
        tree.range_sum(0, 3)
    with pytest.raises(ValueError):
        tree.range_sum(-1, 1)
    for bad in ("x", None, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            tree.add(0, bad)
        with pytest.raises(ValueError):
            tree.set(0, bad)


def test_find_kth_invalid_k():
    tree = FenwickTree([1, 2, 3])
    for bad in (0, -1, 7, 100, "1", True, float("nan")):
        with pytest.raises(ValueError):
            tree.find_kth(bad)
    with pytest.raises(ValueError):
        FenwickTree(3).find_kth(1)  # total is 0


def test_find_kth_rejects_negative_values():
    tree = FenwickTree([5, -1, 5])
    assert tree.total() == 9  # sums still work
    with pytest.raises(ValueError):
        tree.find_kth(3)
    tree.set(1, 1)
    assert tree.find_kth(6) == 1


def test_negative_values_sums():
    tree = FenwickTree([5, -3, 2, -1])
    assert tree.prefix_sum(1) == 2
    assert tree.range_sum(1, 3) == -2
    assert tree.total() == 3
