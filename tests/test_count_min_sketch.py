"""Tests for count_min_sketch."""

import math
import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from count_min_sketch.count_min_sketch import CountMinSketch


def test_empty_estimate_zero():
    sketch = CountMinSketch()
    assert sketch.estimate("anything") == 0
    assert sketch.total == 0
    assert sketch.frequency("anything") == 0.0


def test_single_item_exact():
    sketch = CountMinSketch(width=1024, depth=4)
    for _ in range(7):
        sketch.update("apple")
    assert sketch.estimate("apple") == 7
    assert sketch.total == 7


def test_update_with_count_and_return():
    sketch = CountMinSketch(width=1024, depth=4)
    assert sketch.update("banana", count=5) == 5
    assert sketch.update("banana", count=3) == 8
    assert sketch.total == 8


def test_never_undercounts():
    rng = random.Random(0)
    words = [f"w{i}" for i in range(200)]
    stream = [rng.choice(words) for _ in range(20_000)]
    truth = Counter(stream)
    sketch = CountMinSketch(width=256, depth=4, seed=3)
    for word in stream:
        sketch.update(word)
    for word, count in truth.items():
        assert sketch.estimate(word) >= count


def test_overestimate_within_epsilon_bound():
    rng = random.Random(42)
    words = [f"word_{i}" for i in range(500)]
    weights = [1.0 / (i + 1) for i in range(500)]
    stream = rng.choices(words, weights=weights, k=50_000)
    truth = Counter(stream)
    sketch = CountMinSketch.from_error(epsilon=0.001, delta=0.01, seed=7)
    for word in stream:
        sketch.update(word)
    for word, count in truth.items():
        assert sketch.estimate(word) - count <= 0.001 * len(stream)


def test_from_error_sizing():
    sketch = CountMinSketch.from_error(epsilon=0.01, delta=0.05)
    assert sketch.width == math.ceil(math.e / 0.01)
    assert sketch.depth == math.ceil(math.log(1 / 0.05))
    assert sketch.epsilon == pytest.approx(math.e / sketch.width)
    assert sketch.delta == pytest.approx(math.exp(-sketch.depth))


def test_frequency():
    sketch = CountMinSketch(width=4096, depth=5)
    sketch.update("a", count=30)
    sketch.update("b", count=70)
    assert sketch.frequency("a") == pytest.approx(0.3, abs=0.01)
    assert sketch.frequency("b") == pytest.approx(0.7, abs=0.01)


def test_conservative_update_never_undercounts():
    rng = random.Random(1)
    stream = [f"w{rng.randrange(50)}" for _ in range(5_000)]
    truth = Counter(stream)
    sketch = CountMinSketch(width=64, depth=3, seed=5)
    for word in stream:
        sketch.update(word, conservative=True)
    for word, count in truth.items():
        assert sketch.estimate(word) >= count
    assert sketch.total == 5_000


def test_merge_combines_counts():
    left = CountMinSketch(width=1024, depth=4, seed=2)
    right = CountMinSketch(width=1024, depth=4, seed=2)
    left.update("x", count=10)
    right.update("x", count=5)
    right.update("y", count=3)
    left.merge(right)
    assert left.estimate("x") == 15
    assert left.estimate("y") == 3
    assert left.total == 18


def test_merge_mismatch_rejected():
    sketch = CountMinSketch(width=128, depth=3, seed=0)
    with pytest.raises(ValueError):
        sketch.merge(CountMinSketch(width=256, depth=3, seed=0))
    with pytest.raises(ValueError):
        sketch.merge(CountMinSketch(width=128, depth=3, seed=1))
    with pytest.raises(ValueError):
        sketch.merge("not a sketch")


def test_clear():
    sketch = CountMinSketch(width=128, depth=3)
    sketch.update("x", count=4)
    sketch.clear()
    assert sketch.estimate("x") == 0
    assert sketch.total == 0


def test_non_string_items():
    sketch = CountMinSketch(width=1024, depth=4)
    sketch.update(42, count=3)
    sketch.update(b"bytes", count=2)
    sketch.update(("tuple", 1), count=1)
    assert sketch.estimate(42) == 3
    assert sketch.estimate(b"bytes") == 2
    assert sketch.estimate(("tuple", 1)) == 1


def test_deterministic_same_seed():
    stream = [f"w{i % 37}" for i in range(1_000)]
    estimates = []
    for _ in range(2):
        sketch = CountMinSketch(width=64, depth=3, seed=9)
        for word in stream:
            sketch.update(word)
        estimates.append([sketch.estimate(f"w{i}") for i in range(37)])
    assert estimates[0] == estimates[1]


def test_validation():
    with pytest.raises(ValueError):
        CountMinSketch(width=0)
    with pytest.raises(ValueError):
        CountMinSketch(depth=-1)
    with pytest.raises(ValueError):
        CountMinSketch(width=10.5)
    with pytest.raises(ValueError):
        CountMinSketch(seed="x")
    with pytest.raises(ValueError):
        CountMinSketch.from_error(epsilon=0, delta=0.1)
    with pytest.raises(ValueError):
        CountMinSketch.from_error(epsilon=0.1, delta=1)
    sketch = CountMinSketch()
    with pytest.raises(ValueError):
        sketch.update(None)
    with pytest.raises(ValueError):
        sketch.update("x", count=0)
    with pytest.raises(ValueError):
        sketch.update("x", count=-3)
    with pytest.raises(ValueError):
        sketch.estimate(None)
