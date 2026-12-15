import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from collections import Counter

import pytest

from space_saving_topk.space_saving_topk import SpaceSaving


def test_invalid_capacity_raises():
    with pytest.raises(ValueError, match="positive"):
        SpaceSaving(capacity=0)
    with pytest.raises(ValueError, match="integer"):
        SpaceSaving(capacity=10.5)


def test_exact_when_capacity_covers_distinct_items():
    summary = SpaceSaving(capacity=10)
    summary.add_many(["a", "b", "a", "c", "a", "b"])
    assert summary.total == 6
    assert summary.top_k() == [("a", 3, 0), ("b", 2, 0), ("c", 1, 0)]
    assert summary.estimate("a") == (3, 0)
    assert summary.estimate("missing") == (0, 0)


def test_top_k_limits_and_validates():
    summary = SpaceSaving(capacity=10)
    summary.add_many("abcde")
    assert len(summary.top_k(2)) == 2
    assert len(summary.top_k(100)) == 5
    with pytest.raises(ValueError, match="positive"):
        summary.top_k(0)
    with pytest.raises(ValueError, match="integer"):
        summary.top_k(1.5)


def test_counters_never_exceed_capacity():
    summary = SpaceSaving(capacity=5)
    summary.add_many(f"item-{i}" for i in range(1000))
    assert len(summary) == 5
    assert summary.total == 1000


def test_heavy_hitter_is_always_tracked():
    summary = SpaceSaving(capacity=10)
    stream = ["hot"] * 500 + [f"cold-{i}" for i in range(500)]
    random.Random(0).shuffle(stream)
    summary.add_many(stream)
    assert "hot" in summary
    estimate, error = summary.estimate("hot")
    assert estimate - error <= 500 <= estimate
    assert summary.top_k(1)[0][0] == "hot"


def test_estimates_respect_error_bounds_on_zipf_stream():
    rng = random.Random(42)
    keys = [f"key-{i}" for i in range(2000)]
    weights = [1.0 / (i + 1) for i in range(len(keys))]
    stream = rng.choices(keys, weights=weights, k=50_000)
    truth = Counter(stream)
    summary = SpaceSaving(capacity=50)
    summary.add_many(stream)
    for item, estimate, error in summary.top_k():
        assert estimate - error <= truth[item] <= estimate
    # Every item above total/capacity must be tracked.
    threshold = summary.total / summary.capacity
    for item, count in truth.items():
        if count > threshold:
            assert item in summary


def test_top10_matches_truth_on_skewed_stream():
    rng = random.Random(1)
    keys = [f"k{i}" for i in range(500)]
    stream = rng.choices(keys, weights=[1.0 / (i + 1) for i in range(500)], k=20000)
    truth = Counter(stream)
    summary = SpaceSaving(capacity=100)
    summary.add_many(stream)
    assert {item for item, _, _ in summary.top_k(10)} == {
        item for item, _ in truth.most_common(10)
    }


def test_add_with_count_and_validation():
    summary = SpaceSaving(capacity=3)
    summary.add("a", count=7)
    assert summary.estimate("a") == (7, 0)
    assert summary.total == 7
    with pytest.raises(ValueError, match="count"):
        summary.add("b", count=0)
    with pytest.raises(ValueError, match="count"):
        summary.add("b", count=-2)
    with pytest.raises(ValueError, match="hashable"):
        summary.add(["unhashable"])


def test_untracked_estimate_reports_min_counter_bound():
    summary = SpaceSaving(capacity=2)
    summary.add_many(["a", "a", "a", "b", "b"])
    estimate, error = summary.estimate("never-seen")
    assert estimate == 0
    assert error == 2  # smallest tracked counter


def test_eviction_inherits_count_as_error():
    summary = SpaceSaving(capacity=2)
    summary.add_many(["a", "a", "b", "b", "c"])
    # "c" evicted a counter of 2, so estimate 3 with error 2.
    assert summary.estimate("c") == (3, 2)
    assert len(summary) == 2


def test_heavy_hitters_threshold():
    summary = SpaceSaving(capacity=100)
    summary.add_many(["big"] * 600 + ["small"] * 100 + [f"x{i}" for i in range(300)])
    hitters = summary.heavy_hitters(0.5)
    assert [item for item, _, _ in hitters] == ["big"]
    with pytest.raises(ValueError, match="phi"):
        summary.heavy_hitters(0)
    with pytest.raises(ValueError, match="phi"):
        summary.heavy_hitters(1.5)


def test_merge_combines_summaries():
    left, right = SpaceSaving(capacity=10), SpaceSaving(capacity=10)
    left.add_many(["a"] * 10 + ["b"] * 5)
    right.add_many(["a"] * 3 + ["c"] * 8)
    left.merge(right)
    assert left.total == 26
    assert left.estimate("a") == (13, 0)
    assert left.top_k(1)[0][0] == "a"
    with pytest.raises(ValueError, match="SpaceSaving"):
        left.merge({"a": 1})


def test_merge_prunes_to_capacity():
    left, right = SpaceSaving(capacity=3), SpaceSaving(capacity=3)
    left.add_many(["a"] * 10 + ["b"] * 9 + ["c"] * 8)
    right.add_many(["d"] * 7 + ["e"] * 6 + ["f"] * 5)
    left.merge(right)
    assert len(left) == 3
    assert [item for item, _, _ in left.top_k()] == ["a", "b", "c"]


def test_counters_property_is_a_copy():
    summary = SpaceSaving(capacity=5)
    summary.add_many(["a", "a", "b"])
    snapshot = summary.counters
    snapshot["a"] = (999, 0)
    assert summary.estimate("a") == (2, 0)
    assert summary.max_error == pytest.approx(3 / 5)


def test_add_many_rejects_non_iterable():
    with pytest.raises(ValueError, match="iterable"):
        SpaceSaving().add_many(42)
