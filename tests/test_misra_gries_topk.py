"""Tests for misra_gries_topk."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from collections import Counter

import pytest

from misra_gries_topk.misra_gries_topk import MisraGries


def _stream():
    rng = random.Random(11)
    stream = (["a"] * 8000 + ["b"] * 6000 + ["c"] * 4000
              + [f"rare-{rng.randrange(5000)}" for _ in range(12000)])
    rng.shuffle(stream)
    return stream


def test_heavy_hitters_all_found():
    stream = _stream()
    summary = MisraGries(k=10).update_many(stream)
    tracked = summary.counters()
    for item in ("a", "b", "c"):  # each > n / 11
        assert item in tracked


def test_estimates_never_overcount():
    stream = _stream()
    truth = Counter(stream)
    summary = MisraGries(k=10).update_many(stream)
    for item, estimate in summary.counters().items():
        assert estimate <= truth[item]


def test_undercount_within_bound():
    stream = _stream()
    truth = Counter(stream)
    summary = MisraGries(k=10).update_many(stream)
    for item in ("a", "b", "c"):
        assert truth[item] - summary.estimate(item) <= summary.error_bound()


def test_at_most_k_counters():
    summary = MisraGries(k=5).update_many(f"item-{i}" for i in range(10000))
    assert summary.num_counters <= 5
    assert summary.total == 10000


def test_exact_when_distinct_fits_in_k():
    summary = MisraGries(k=10).update_many(["x"] * 7 + ["y"] * 3 + ["z"])
    assert summary.estimate("x") == 7
    assert summary.estimate("y") == 3
    assert summary.estimate("missing") == 0


def test_k1_majority_vote():
    # k=1 is Boyer-Moore: the majority item must survive.
    stream = ["maj"] * 60 + [f"other-{i}" for i in range(40)]
    random.Random(1).shuffle(stream)
    summary = MisraGries(k=1).update_many(stream)
    assert "maj" in summary.counters()


def test_top_sorted_descending():
    summary = MisraGries(k=10).update_many(["a"] * 5 + ["b"] * 9 + ["c"] * 2)
    assert summary.top() == [("b", 9), ("a", 5), ("c", 2)]
    assert summary.top(2) == [("b", 9), ("a", 5)]


def test_heavy_hitters_phi():
    summary = MisraGries(k=10).update_many(_stream())
    assert [i for i, _ in summary.heavy_hitters(0.1)] == ["a", "b"]


def test_weighted_update_and_total():
    summary = MisraGries(k=3)
    summary.update("a", count=4)
    assert summary.estimate("a") == 4
    assert summary.total == 4


def test_merge_preserves_heavy_hitters():
    stream = _stream()
    left = MisraGries(k=10).update_many(stream[:15000])
    right = MisraGries(k=10).update_many(stream[15000:])
    left.merge(right)
    assert left.total == len(stream)
    assert left.num_counters <= 10
    for item in ("a", "b", "c"):
        assert item in left.counters()


def test_merge_incompatible_rejected():
    with pytest.raises(ValueError):
        MisraGries(k=5).merge(MisraGries(k=6))
    with pytest.raises(ValueError):
        MisraGries(k=5).merge("nope")


def test_bad_k_rejected():
    for bad in (0, -1, 2.5, "10"):
        with pytest.raises(ValueError):
            MisraGries(k=bad)


def test_bad_inputs_rejected():
    summary = MisraGries(k=5)
    with pytest.raises(ValueError):
        summary.update(None)
    with pytest.raises(ValueError):
        summary.update(["unhashable"])
    with pytest.raises(ValueError):
        summary.update("a", count=0)
    with pytest.raises(ValueError):
        summary.update_many("abc")
    with pytest.raises(ValueError):
        summary.heavy_hitters(0)
    with pytest.raises(ValueError):
        summary.heavy_hitters(1.5)
    with pytest.raises(ValueError):
        summary.top(0)
