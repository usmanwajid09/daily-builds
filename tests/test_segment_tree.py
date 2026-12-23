"""Tests for segment_tree."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from segment_tree.segment_tree import SegmentTree


@pytest.fixture()
def tree():
    return SegmentTree([5, 2, 8, 1, 9, 3, 7, 4])


def test_range_sum_full(tree):
    assert tree.range_sum(0, 7) == 39


def test_range_sum_partial(tree):
    assert tree.range_sum(2, 5) == 21
    assert tree.range_sum(3, 3) == 1


def test_range_min_max(tree):
    assert tree.range_min(0, 7) == 1
    assert tree.range_max(0, 7) == 9
    assert tree.range_min(4, 7) == 3
    assert tree.range_max(0, 2) == 8


def test_point_update(tree):
    tree.point_update(3, 10)
    assert tree.range_sum(0, 7) == 48
    assert tree.range_min(0, 7) == 2
    assert tree.range_max(0, 7) == 10
    assert tree.to_list() == [5, 2, 8, 10, 9, 3, 7, 4]


def test_range_add(tree):
    tree.range_add(1, 4, 100)
    assert tree.to_list() == [5, 102, 108, 101, 109, 3, 7, 4]
    assert tree.range_sum(0, 7) == 439
    assert tree.range_min(0, 7) == 3
    assert tree.range_max(0, 7) == 109


def test_range_add_negative_and_overlap(tree):
    tree.range_add(0, 7, -1)
    tree.range_add(0, 3, 10)
    assert tree.to_list() == [14, 11, 17, 10, 8, 2, 6, 3]
    assert tree.range_sum(0, 7) == 71


def test_point_update_after_range_add(tree):
    tree.range_add(0, 7, 50)
    tree.point_update(0, 0)
    assert tree.range_sum(0, 0) == 0
    assert tree.range_sum(1, 1) == 52
    assert tree.range_min(0, 7) == 0


def test_single_element():
    t = SegmentTree([42])
    assert len(t) == 1
    assert t.range_sum(0, 0) == t.range_min(0, 0) == t.range_max(0, 0) == 42
    t.range_add(0, 0, -2)
    assert t.to_list() == [40]


def test_floats_and_negatives():
    t = SegmentTree([-1.5, 2.5, -3.0])
    assert t.range_sum(0, 2) == pytest.approx(-2.0)
    assert t.range_min(0, 2) == -3.0
    assert t.range_max(0, 2) == 2.5


def test_matches_naive_after_mixed_ops():
    import random
    rng = random.Random(7)
    data = [rng.randint(-20, 20) for _ in range(30)]
    t = SegmentTree(data)
    for _ in range(60):
        lo, hi = sorted(rng.sample(range(30), 2))
        if rng.random() < 0.5:
            delta = rng.randint(-5, 5)
            t.range_add(lo, hi, delta)
            data = [v + delta if lo <= i <= hi else v
                    for i, v in enumerate(data)]
        else:
            idx, val = rng.randrange(30), rng.randint(-20, 20)
            t.point_update(idx, val)
            data[idx] = val
        assert t.range_sum(lo, hi) == sum(data[lo:hi + 1])
        assert t.range_min(lo, hi) == min(data[lo:hi + 1])
        assert t.range_max(lo, hi) == max(data[lo:hi + 1])
    assert t.to_list() == data


def test_empty_raises():
    with pytest.raises(ValueError):
        SegmentTree([])


def test_non_numeric_raises():
    with pytest.raises(TypeError):
        SegmentTree([1, "two", 3])
    with pytest.raises(TypeError):
        SegmentTree("123")
    with pytest.raises(TypeError):
        SegmentTree([True, False])


def test_out_of_range_raises(tree):
    with pytest.raises(IndexError):
        tree.range_sum(0, 8)
    with pytest.raises(IndexError):
        tree.range_min(-1, 3)
    with pytest.raises(IndexError):
        tree.point_update(8, 0)
    with pytest.raises(IndexError):
        tree.range_add(0, 99, 1)


def test_inverted_range_raises(tree):
    with pytest.raises(ValueError):
        tree.range_sum(5, 2)
    with pytest.raises(ValueError):
        tree.range_add(3, 1, 5)


def test_bad_types_raise(tree):
    with pytest.raises(TypeError):
        tree.point_update(0, "x")
    with pytest.raises(TypeError):
        tree.range_add(0, 1, None)
    with pytest.raises(TypeError):
        tree.range_sum(0.5, 2)
