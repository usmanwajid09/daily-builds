"""Tests for heavy_keeper."""

import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from heavy_keeper.heavy_keeper import HeavyKeeper


def test_empty_top():
    keeper = HeavyKeeper(k=5)
    assert keeper.top() == []
    assert keeper.estimate("nothing") == 0
    assert keeper.total == 0


def test_small_stream_exact():
    keeper = HeavyKeeper(k=3, width=1024, depth=4, seed=0)
    keeper.add_many(["a"] * 10 + ["b"] * 5 + ["c"] * 3 + ["d"])
    assert keeper.top() == [("a", 10), ("b", 5), ("c", 3)]
    assert keeper.estimate("a") == 10
    assert keeper.total == 19


def test_add_with_count():
    keeper = HeavyKeeper(k=5, width=1024, depth=4)
    assert keeper.add("hot", count=100) == 100
    assert keeper.add("hot", count=50) == 150
    assert keeper.top(1) == [("hot", 150)]
    assert keeper.total == 150


def test_top_k_limit_and_override():
    keeper = HeavyKeeper(k=2, width=2048, depth=4)
    for i in range(10):
        keeper.add(f"item_{i}", count=100 - i)
    assert len(keeper.top()) == 2
    assert len(keeper.top(5)) == 5
    assert keeper.top(1)[0][0] == "item_0"


def test_zipf_stream_recovers_top10():
    rng = random.Random(42)
    items = [f"item_{i}" for i in range(20_000)]
    weights = [1.0 / (i + 1) for i in range(20_000)]
    stream = rng.choices(items, weights=weights, k=200_000)
    truth = Counter(stream)
    keeper = HeavyKeeper(k=10, width=1024, depth=4, seed=7)
    keeper.add_many(stream)
    true_top = {item for item, _ in truth.most_common(10)}
    found = {item for item, _ in keeper.top()}
    assert len(true_top & found) >= 9
    for item, est in keeper.top():
        assert est == pytest.approx(truth[item], rel=0.05)


def test_heavy_hitter_survives_cold_flood():
    keeper = HeavyKeeper(k=5, width=256, depth=4, seed=1)
    keeper.add("heavy", count=1_000)
    for i in range(50_000):
        keeper.add(f"cold_{i}")
    assert keeper.top(1)[0][0] == "heavy"
    assert keeper.estimate("heavy") >= 900


def test_late_heavy_hitter_overtakes():
    keeper = HeavyKeeper(k=3, width=512, depth=4, seed=2)
    for i in range(5_000):
        keeper.add(f"early_{i % 100}")
    keeper.add("late", count=2_000)
    assert keeper.top(1)[0] == ("late", 2_000)


def test_estimates_not_inflated():
    # Unlike Count-Min, collision pressure must not inflate counts.
    rng = random.Random(0)
    stream = [f"w{rng.randrange(5_000)}" for _ in range(50_000)]
    truth = Counter(stream)
    keeper = HeavyKeeper(k=10, width=128, depth=3, seed=4)
    keeper.add_many(stream)
    for item, est in keeper.top():
        assert est <= truth[item]


def test_deterministic_same_seed():
    rng = random.Random(9)
    stream = [f"w{rng.randrange(500)}" for _ in range(20_000)]
    tops = []
    for _ in range(2):
        keeper = HeavyKeeper(k=10, width=128, depth=3, seed=6)
        keeper.add_many(stream)
        tops.append(keeper.top())
    assert tops[0] == tops[1]


def test_non_string_items():
    keeper = HeavyKeeper(k=5, width=1024, depth=4)
    keeper.add(42, count=10)
    keeper.add(b"bytes", count=5)
    keeper.add(("tuple", 1), count=3)
    assert keeper.estimate(42) == 10
    assert keeper.top(1) == [(42, 10)]


def test_clear():
    keeper = HeavyKeeper(k=5)
    keeper.add_many(["a"] * 10)
    keeper.clear()
    assert keeper.top() == []
    assert keeper.estimate("a") == 0
    assert keeper.total == 0


def test_unseen_estimate_zero():
    keeper = HeavyKeeper(k=5, width=1024, depth=4)
    keeper.add_many(["a"] * 100)
    assert keeper.estimate("never-seen") == 0


def test_validation():
    with pytest.raises(ValueError):
        HeavyKeeper(k=0)
    with pytest.raises(ValueError):
        HeavyKeeper(width=0)
    with pytest.raises(ValueError):
        HeavyKeeper(depth=-2)
    with pytest.raises(ValueError):
        HeavyKeeper(decay=1.0)
    with pytest.raises(ValueError):
        HeavyKeeper(decay=0.5)
    with pytest.raises(ValueError):
        HeavyKeeper(seed="x")
    keeper = HeavyKeeper()
    with pytest.raises(ValueError):
        keeper.add(None)
    with pytest.raises(ValueError):
        keeper.add("x", count=0)
    with pytest.raises(ValueError):
        keeper.add_many("a string")
    with pytest.raises(ValueError):
        keeper.estimate(None)
    with pytest.raises(ValueError):
        keeper.top(0)
