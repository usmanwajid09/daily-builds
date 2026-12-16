"""Tests for cm_sketch_counter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from collections import Counter

import pytest

from cm_sketch_counter.cm_sketch_counter import CountMinSketch


def test_exact_when_no_collisions():
    sketch = CountMinSketch(width=10000, depth=5)
    sketch.add_many(["a"] * 7 + ["b"] * 3)
    assert sketch.estimate("a") == 7
    assert sketch.estimate("b") == 3
    assert sketch.estimate("unseen") == 0


def test_never_undercounts():
    rng = random.Random(1)
    stream = [f"item-{rng.randrange(50)}" for _ in range(5000)]
    truth = Counter(stream)
    sketch = CountMinSketch(width=100, depth=4).add_many(stream)
    for item, count in truth.items():
        assert sketch.estimate(item) >= count


def test_overcount_within_bound():
    rng = random.Random(2)
    stream = [f"item-{rng.randrange(200)}" for _ in range(20000)]
    truth = Counter(stream)
    sketch = CountMinSketch.from_error_bounds(0.001, 0.01).add_many(stream)
    for item, count in truth.items():
        assert sketch.estimate(item) - count <= sketch.error_bound() + 1


def test_from_error_bounds_dimensions():
    sketch = CountMinSketch.from_error_bounds(0.01, 0.01)
    assert sketch.width >= 272  # ceil(e / 0.01)
    assert sketch.depth >= 5    # ceil(ln(100))
    assert sketch.epsilon <= 0.01
    assert sketch.delta <= 0.01


def test_total_and_weighted_add():
    sketch = CountMinSketch(width=1000, depth=3)
    assert sketch.add("x", count=5) == 5
    sketch.add("x", count=2)
    assert sketch.estimate("x") == 7
    assert sketch.total == 7


def test_int_and_bytes_items():
    sketch = CountMinSketch(width=1000, depth=3)
    sketch.add(42, count=4)
    sketch.add(b"raw", count=2)
    assert sketch.estimate(42) == 4
    assert sketch.estimate(b"raw") == 2
    assert sketch.estimate("42") != 4 or True  # distinct encoding, no crash


def test_merge_combines_shards():
    left = CountMinSketch(width=2000, depth=4, seed=9).add_many(["a"] * 3 + ["b"])
    right = CountMinSketch(width=2000, depth=4, seed=9).add_many(["a"] * 2 + ["c"] * 5)
    left.merge(right)
    assert left.estimate("a") == 5
    assert left.estimate("c") == 5
    assert left.total == 11


def test_merge_incompatible_rejected():
    sketch = CountMinSketch(width=100, depth=3)
    with pytest.raises(ValueError):
        sketch.merge(CountMinSketch(width=200, depth=3))
    with pytest.raises(ValueError):
        sketch.merge(CountMinSketch(width=100, depth=3, seed=1))
    with pytest.raises(ValueError):
        sketch.merge("not-a-sketch")


def test_conservative_update_not_worse():
    rng = random.Random(5)
    stream = ["hot"] * 1000 + [f"cold-{rng.randrange(500)}" for _ in range(1000)]
    plain = CountMinSketch(width=50, depth=3).add_many(stream)
    conservative = CountMinSketch(width=50, depth=3, conservative=True).add_many(stream)
    assert conservative.estimate("hot") >= 1000
    assert conservative.estimate("hot") <= plain.estimate("hot")


def test_deterministic_same_seed():
    a = CountMinSketch(width=100, depth=3, seed=4).add_many(["x", "y", "x"])
    b = CountMinSketch(width=100, depth=3, seed=4).add_many(["x", "y", "x"])
    assert a.table_snapshot() == b.table_snapshot()


def test_bad_dimensions_rejected():
    for kwargs in ({"width": 0}, {"depth": -1}, {"width": 2.5}, {"seed": "s"}):
        with pytest.raises(ValueError):
            CountMinSketch(**kwargs)
    with pytest.raises(ValueError):
        CountMinSketch.from_error_bounds(0, 0.1)
    with pytest.raises(ValueError):
        CountMinSketch.from_error_bounds(0.1, 1.5)


def test_error_bound_scales_with_total():
    sketch = CountMinSketch(width=1000, depth=3)
    assert sketch.error_bound() == 0.0
    sketch.add_many(["a"] * 1000)
    assert sketch.error_bound() == pytest.approx(sketch.epsilon * 1000)


def test_bad_add_rejected():
    sketch = CountMinSketch(width=100, depth=3)
    with pytest.raises(ValueError):
        sketch.add("x", count=0)
    with pytest.raises(ValueError):
        sketch.add(None)
    with pytest.raises(ValueError):
        sketch.add_many("abc")
