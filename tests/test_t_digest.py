"""Tests for t_digest."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from t_digest.t_digest import TDigest


def exact_quantile(sorted_values, q):
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def test_single_value():
    digest = TDigest()
    digest.add(42.0)
    assert digest.quantile(0.0) == 42.0
    assert digest.quantile(0.5) == 42.0
    assert digest.quantile(1.0) == 42.0
    assert digest.mean == 42.0
    assert digest.min == digest.max == 42.0
    assert digest.count == 1


def test_min_max_exact():
    digest = TDigest()
    digest.add_many([5.0, -3.0, 100.0, 7.5])
    assert digest.min == -3.0
    assert digest.max == 100.0
    assert digest.quantile(0.0) == -3.0
    assert digest.quantile(1.0) == 100.0


def test_mean_exact():
    digest = TDigest()
    digest.add_many(range(101))  # 0..100
    assert digest.mean == pytest.approx(50.0)
    assert digest.count == 101


def test_uniform_quantiles():
    values = list(range(10_000))
    random.Random(0).shuffle(values)
    digest = TDigest(compression=100)
    digest.add_many(values)
    assert digest.quantile(0.5) == pytest.approx(5_000, rel=0.02)
    assert digest.quantile(0.9) == pytest.approx(9_000, rel=0.02)
    assert digest.quantile(0.99) == pytest.approx(9_900, rel=0.02)
    assert digest.quantile(0.01) == pytest.approx(100, rel=0.10)


def test_lognormal_tail_quantiles():
    rng = random.Random(42)
    values = [rng.lognormvariate(3.5, 0.9) for _ in range(100_000)]
    digest = TDigest(compression=100)
    digest.add_many(values)
    ordered = sorted(values)
    for q in (0.5, 0.9, 0.95, 0.99):
        assert digest.quantile(q) == pytest.approx(
            exact_quantile(ordered, q), rel=0.05)
    assert digest.quantile(0.999) == pytest.approx(
        exact_quantile(ordered, 0.999), rel=0.15)


def test_quantiles_monotonic():
    rng = random.Random(3)
    digest = TDigest(compression=50)
    digest.add_many(rng.gauss(0, 1) for _ in range(20_000))
    quantiles = [digest.quantile(q / 20) for q in range(21)]
    assert quantiles == sorted(quantiles)


def test_cdf():
    digest = TDigest(compression=100)
    digest.add_many(range(10_000))
    assert digest.cdf(-1) == 0.0
    assert digest.cdf(10_000) == 1.0
    assert digest.cdf(5_000) == pytest.approx(0.5, abs=0.02)
    assert digest.cdf(9_000) == pytest.approx(0.9, abs=0.02)


def test_cdf_quantile_round_trip():
    rng = random.Random(5)
    digest = TDigest(compression=100)
    digest.add_many(rng.gauss(100, 15) for _ in range(50_000))
    for q in (0.1, 0.5, 0.9, 0.99):
        assert digest.cdf(digest.quantile(q)) == pytest.approx(q, abs=0.02)


def test_centroid_count_bounded():
    rng = random.Random(0)
    digest = TDigest(compression=100)
    digest.add_many(rng.random() for _ in range(100_000))
    assert len(digest.centroids) <= 200  # O(compression), not O(n)
    total_weight = sum(w for _, w in digest.centroids)
    assert total_weight == pytest.approx(100_000)


def test_merge():
    rng = random.Random(42)
    values = [rng.lognormvariate(3.5, 0.9) for _ in range(40_000)]
    whole = TDigest(compression=100)
    whole.add_many(values)
    merged = TDigest(compression=100)
    for part in range(4):
        host = TDigest(compression=100)
        host.add_many(values[part::4])
        merged.merge(host)
    assert merged.count == whole.count
    assert merged.mean == pytest.approx(whole.mean)
    assert merged.min == whole.min and merged.max == whole.max
    assert merged.quantile(0.99) == pytest.approx(
        whole.quantile(0.99), rel=0.05)
    assert merged.median() == pytest.approx(whole.median(), rel=0.02)


def test_merge_empty_is_noop_and_into_empty():
    digest = TDigest()
    digest.add_many([1.0, 2.0, 3.0])
    digest.merge(TDigest())
    assert digest.count == 3
    empty = TDigest()
    empty.merge(digest)
    assert empty.count == 3
    assert empty.median() == pytest.approx(2.0, abs=0.5)


def test_weighted_add():
    digest = TDigest()
    digest.add(0.0, weight=90)
    digest.add(100.0, weight=10)
    assert digest.count == 100
    assert digest.mean == pytest.approx(10.0)
    # 90% of mass sits at 0; centroid-centre interpolation smooths the
    # two-point distribution a little, but the median stays near 0.
    assert digest.quantile(0.4) == pytest.approx(0.0, abs=1.0)
    assert digest.median() == pytest.approx(0.0, abs=15.0)
    assert digest.quantile(0.99) > 50.0


def test_clear():
    digest = TDigest()
    digest.add_many([1.0, 2.0])
    digest.clear()
    assert digest.count == 0
    with pytest.raises(ValueError):
        digest.quantile(0.5)


def test_validation():
    with pytest.raises(ValueError):
        TDigest(compression=5)
    with pytest.raises(ValueError):
        TDigest(compression="high")
    digest = TDigest()
    with pytest.raises(ValueError):
        digest.quantile(0.5)          # empty
    with pytest.raises(ValueError):
        digest.cdf(1.0)               # empty
    with pytest.raises(ValueError):
        digest.mean                   # empty
    digest.add(1.0)
    with pytest.raises(ValueError):
        digest.quantile(-0.1)
    with pytest.raises(ValueError):
        digest.quantile(1.1)
    with pytest.raises(ValueError):
        digest.add(float("nan"))
    with pytest.raises(ValueError):
        digest.add(float("inf"))
    with pytest.raises(ValueError):
        digest.add("fast")
    with pytest.raises(ValueError):
        digest.add(1.0, weight=0)
    with pytest.raises(ValueError):
        digest.add_many("123")
    with pytest.raises(ValueError):
        digest.merge("not a digest")
