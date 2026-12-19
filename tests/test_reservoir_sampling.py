"""Tests for reservoir_sampling."""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from reservoir_sampling.reservoir_sampling import (
    ReservoirSampler,
    WeightedReservoirSampler,
    reservoir_sample,
)


def test_keeps_everything_when_stream_shorter_than_k():
    sampler = ReservoirSampler(k=10, seed=0)
    sampler.add_many([1, 2, 3])
    assert sampler.sample == [1, 2, 3]
    assert sampler.seen == 3
    assert not sampler.is_full
    assert len(sampler) == 3


def test_sample_size_is_k_for_long_stream():
    sampler = ReservoirSampler(k=25, seed=0)
    sampler.add_many(range(10_000))
    assert len(sampler.sample) == 25
    assert sampler.is_full
    assert sampler.seen == 10_000


def test_sample_items_are_distinct_stream_members():
    sampler = ReservoirSampler(k=50, seed=1)
    sampler.add_many(range(5_000))
    assert len(set(sampler.sample)) == 50
    assert all(0 <= x < 5_000 for x in sampler.sample)


def test_deterministic_with_seed():
    a = reservoir_sample(range(1_000), k=10, seed=42)
    b = reservoir_sample(range(1_000), k=10, seed=42)
    assert a == b
    assert len(a) == 10


def test_accepts_generator_stream():
    sampler = ReservoirSampler(k=5, seed=0)
    sampler.add_many(x * x for x in range(100))
    assert sampler.seen == 100
    assert all(int(x ** 0.5) ** 2 == x for x in sampler.sample)


def test_uniformity_k1():
    counts = Counter()
    for seed in range(4_000):
        sampler = ReservoirSampler(k=1, seed=seed)
        sampler.add_many(list("abcd"))
        counts[sampler.sample[0]] += 1
    for letter in "abcd":
        assert 850 < counts[letter] < 1_150  # expect ~1000 each


def test_uniformity_inclusion_rate():
    # Each of 100 items should land in a k=10 reservoir ~10% of trials.
    counts = Counter()
    for seed in range(2_000):
        counts.update(reservoir_sample(range(100), k=10, seed=seed))
    for item in range(100):
        assert 140 < counts[item] < 260  # expect ~200 each


def test_add_returns_whether_kept():
    sampler = ReservoirSampler(k=2, seed=0)
    assert sampler.add("a") is True
    assert sampler.add("b") is True
    results = [sampler.add(f"x{i}") for i in range(100)]
    assert any(results) and not all(results)


def test_sample_is_a_copy():
    sampler = ReservoirSampler(k=3, seed=0)
    sampler.add_many([1, 2, 3])
    sampler.sample.append(99)
    assert sampler.sample == [1, 2, 3]


def test_clear():
    sampler = ReservoirSampler(k=3, seed=0)
    sampler.add_many(range(100))
    sampler.clear()
    assert sampler.sample == []
    assert sampler.seen == 0


def test_weighted_keeps_everything_when_short():
    sampler = WeightedReservoirSampler(k=5, seed=0)
    sampler.add_many([("a", 1.0), ("b", 2.0)])
    assert sorted(sampler.sample) == ["a", "b"]
    assert sampler.seen == 2


def test_weighted_heavy_item_usually_wins():
    wins = 0
    for seed in range(500):
        sampler = WeightedReservoirSampler(k=1, seed=seed)
        sampler.add("heavy", weight=9.0)
        sampler.add("light", weight=1.0)
        wins += sampler.sample == ["heavy"]
    assert 400 < wins < 500  # expect ~450 (90%)


def test_weighted_sample_size_and_membership():
    sampler = WeightedReservoirSampler(k=10, seed=2)
    for i in range(1_000):
        sampler.add(i, weight=1.0 + i)
    assert len(sampler.sample) == 10
    assert len(set(sampler.sample)) == 10
    assert sampler.is_full


def test_validation():
    with pytest.raises(ValueError):
        ReservoirSampler(k=0)
    with pytest.raises(ValueError):
        ReservoirSampler(k=-1)
    with pytest.raises(ValueError):
        ReservoirSampler(k=2.5)
    sampler = ReservoirSampler(k=3)
    with pytest.raises(ValueError):
        sampler.add(None)
    with pytest.raises(ValueError):
        sampler.add_many("abcd")
    with pytest.raises(ValueError):
        reservoir_sample(range(10), k=0)


def test_weighted_validation():
    with pytest.raises(ValueError):
        WeightedReservoirSampler(k=0)
    sampler = WeightedReservoirSampler(k=3)
    with pytest.raises(ValueError):
        sampler.add("x", weight=0)
    with pytest.raises(ValueError):
        sampler.add("x", weight=-1)
    with pytest.raises(ValueError):
        sampler.add("x", weight=float("inf"))
    with pytest.raises(ValueError):
        sampler.add(None, weight=1.0)
    with pytest.raises(ValueError):
        sampler.add_many([("x",)])       # not a pair
    with pytest.raises(ValueError):
        sampler.add_many("not pairs")
