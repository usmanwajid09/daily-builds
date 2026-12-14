"""Tests for the Count Sketch streaming frequency estimator."""

from collections import Counter

import numpy as np
import pytest

from count_sketch.count_sketch import CountSketch


def _stream(seed=0, n=30_000, vocab=300):
    rng = np.random.default_rng(seed)
    words = [f"word_{i}" for i in range(vocab)]
    probs = 1.0 / (np.arange(1, vocab + 1) ** 1.1)
    probs /= probs.sum()
    return rng.choice(words, size=n, p=probs)


def test_single_key_estimate_is_exact():
    sketch = CountSketch(width=64, depth=5)
    sketch.update("apple", count=17)
    assert sketch.estimate("apple") == pytest.approx(17.0)
    assert sketch.total_count_ == 17.0


def test_unseen_key_estimates_zero_in_empty_sketch():
    assert CountSketch().estimate("ghost") == 0.0


def test_estimates_track_true_frequencies():
    stream = _stream()
    truth = Counter(stream)
    sketch = CountSketch(width=1024, depth=5, seed=0).update_many(stream)
    for word, count in truth.most_common(10):
        assert sketch.estimate(word) == pytest.approx(count, abs=0.1 * count + 5)
    errors = [abs(sketch.estimate(w) - c) for w, c in truth.items()]
    assert np.mean(errors) < 5.0


def test_decrements_supported():
    sketch = CountSketch(width=128, depth=5)
    sketch.update("x", count=10).update("x", count=-4)
    assert sketch.estimate("x") == pytest.approx(6.0)
    assert sketch.total_count_ == 6.0


def test_int_and_tuple_keys():
    sketch = CountSketch(width=128, depth=3)
    sketch.update(42, count=5).update(("a", 1), count=3)
    assert sketch.estimate(42) == pytest.approx(5.0)
    assert sketch.estimate(("a", 1)) == pytest.approx(3.0)
    # int 42 and str "42" are different keys
    assert sketch.estimate("42") != pytest.approx(5.0)


def test_merge_combines_counts():
    left = CountSketch(width=256, depth=5, seed=1)
    right = CountSketch(width=256, depth=5, seed=1)
    left.update_many(["a"] * 30 + ["b"] * 10)
    right.update_many(["a"] * 20 + ["c"] * 7)
    merged = left.merge(right)
    assert merged.estimate("a") == pytest.approx(50.0, abs=2)
    assert merged.estimate("c") == pytest.approx(7.0, abs=2)
    assert merged.total_count_ == 67.0
    # Inputs are not modified by merging.
    assert left.estimate("a") == pytest.approx(30.0, abs=2)


def test_heavy_hitters_top_k_sorted():
    sketch = CountSketch(width=512, depth=5, seed=0)
    sketch.update_many(["hot"] * 500 + ["warm"] * 100 + ["cold"] * 5)
    top = sketch.heavy_hitters(top_k=2)
    assert [k for k, _ in top] == ["hot", "warm"]
    assert top[0][1] == pytest.approx(500.0, abs=5)


def test_heavy_hitters_min_count_and_default():
    sketch = CountSketch(width=512, depth=5, seed=0)
    sketch.update_many(["hot"] * 900 + ["warm"] * 90 + ["cold"] * 10)
    assert [k for k, _ in sketch.heavy_hitters(min_count=50)] == ["hot", "warm"]
    # Default keeps keys >= 1% of the total (1000) -> >= 10.
    assert "hot" in [k for k, _ in sketch.heavy_hitters()]


def test_numpy_string_keys_match_python_strings():
    sketch = CountSketch(width=128, depth=3)
    sketch.update_many(np.array(["a", "a", "b"]))
    assert sketch.estimate("a") == pytest.approx(2.0)
    assert sketch.heavy_hitters(top_k=1)[0][0] == "a"


def test_len_counts_distinct_keys():
    sketch = CountSketch()
    sketch.update_many(["a", "b", "a", "c"])
    assert len(sketch) == 3


def test_deterministic_across_instances():
    stream = _stream(n=2000, vocab=50)
    a = CountSketch(width=128, depth=5, seed=9).update_many(stream)
    b = CountSketch(width=128, depth=5, seed=9).update_many(stream)
    np.testing.assert_allclose(a.table_, b.table_)


def test_invalid_shape_and_seed():
    with pytest.raises(ValueError):
        CountSketch(width=0)
    with pytest.raises(ValueError):
        CountSketch(depth=-1)
    with pytest.raises(ValueError):
        CountSketch(seed=1.5)


def test_invalid_count_and_key():
    sketch = CountSketch()
    with pytest.raises(ValueError):
        sketch.update("a", count=0)
    with pytest.raises(ValueError):
        sketch.update("a", count=np.inf)
    with pytest.raises(ValueError):
        sketch.update(None)
    with pytest.raises(ValueError):
        sketch.update(1.5)


def test_failed_update_leaves_state_unchanged():
    sketch = CountSketch()
    sketch.update("a", count=3)
    with pytest.raises(ValueError):
        sketch.update(None, count=5)
    assert sketch.total_count_ == 3.0
    assert len(sketch) == 1


def test_merge_incompatible_raises():
    sketch = CountSketch(width=64, depth=3, seed=0)
    with pytest.raises(ValueError):
        sketch.merge(CountSketch(width=128, depth=3, seed=0))
    with pytest.raises(ValueError):
        sketch.merge(CountSketch(width=64, depth=3, seed=1))
    with pytest.raises(ValueError):
        sketch.merge("not a sketch")


def test_heavy_hitters_bad_args_raise():
    sketch = CountSketch().update("a")
    with pytest.raises(ValueError):
        sketch.heavy_hitters(top_k=0)
    with pytest.raises(ValueError):
        sketch.heavy_hitters(min_count=np.nan)
