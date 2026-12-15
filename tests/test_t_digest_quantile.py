import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random

import pytest

from t_digest_quantile.t_digest_quantile import TDigest


def test_empty_digest_queries_raise():
    digest = TDigest()
    with pytest.raises(ValueError, match="empty"):
        digest.quantile(0.5)
    with pytest.raises(ValueError, match="empty"):
        digest.cdf(1.0)
    with pytest.raises(ValueError, match="empty"):
        _ = digest.min


def test_invalid_compression_raises():
    with pytest.raises(ValueError, match="at least 10"):
        TDigest(compression=5)
    with pytest.raises(ValueError, match="integer"):
        TDigest(compression=100.5)


def test_invalid_observation_raises():
    digest = TDigest()
    with pytest.raises(ValueError, match="finite"):
        digest.add(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        digest.add(float("inf"))
    with pytest.raises(ValueError, match="real number"):
        digest.add("fast")
    with pytest.raises(ValueError, match="weight"):
        digest.add(1.0, weight=0)
    with pytest.raises(ValueError, match="weight"):
        digest.add(1.0, weight=-2)


def test_single_value():
    digest = TDigest()
    digest.add(7.5)
    assert digest.count == 1
    assert digest.min == digest.max == 7.5
    assert digest.quantile(0.5) == 7.5
    assert digest.quantile(0) == 7.5
    assert digest.quantile(1) == 7.5


def test_quantile_out_of_range_raises():
    digest = TDigest()
    digest.add_many([1, 2, 3])
    with pytest.raises(ValueError, match="between 0 and 1"):
        digest.quantile(-0.1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        digest.quantile(1.5)


def test_uniform_stream_quantiles():
    digest = TDigest(compression=100)
    digest.add_many(range(10000))
    assert digest.count == 10000
    assert digest.min == 0
    assert digest.max == 9999
    assert digest.median() == pytest.approx(4999.5, abs=60)
    assert digest.quantile(0.9) == pytest.approx(8999.5, abs=80)
    assert digest.quantile(0.1) == pytest.approx(999.5, abs=80)
    assert digest.quantile(0.99) == pytest.approx(9899.5, abs=60)


def test_centroid_count_stays_bounded():
    digest = TDigest(compression=50)
    digest.add_many(range(100_000))
    digest.quantile(0.5)  # force a compress
    assert len(digest) < 500
    assert len(digest) < digest.count / 100


def test_cdf_endpoints_and_midpoint():
    digest = TDigest()
    digest.add_many(range(10000))
    assert digest.cdf(-5) == 0.0
    assert digest.cdf(20000) == 1.0
    assert digest.cdf(5000) == pytest.approx(0.5, abs=0.02)
    assert digest.cdf(9000) == pytest.approx(0.9, abs=0.02)


def test_quantile_is_monotonic():
    rng = random.Random(1)
    digest = TDigest()
    digest.add_many(rng.gauss(0, 1) for _ in range(5000))
    values = [digest.quantile(q / 20) for q in range(21)]
    assert values == sorted(values)


def test_merge_combines_streams():
    left, right = TDigest(), TDigest()
    left.add_many(range(5000))
    right.add_many(range(5000, 10000))
    left.merge(right)
    assert left.count == 10000
    assert left.min == 0 and left.max == 9999
    assert left.median() == pytest.approx(4999.5, abs=80)


def test_merge_empty_and_wrong_type():
    digest = TDigest()
    digest.add_many([1, 2, 3])
    digest.merge(TDigest())
    assert digest.count == 3
    with pytest.raises(ValueError, match="TDigest"):
        digest.merge([1, 2, 3])


def test_weighted_observations():
    digest = TDigest()
    digest.add(0.0, weight=90)
    digest.add(100.0, weight=10)
    assert digest.count == 100
    assert digest.median() == pytest.approx(0.0, abs=15)
    assert digest.quantile(0.99) > 50


def test_normal_distribution_median_and_iqr():
    rng = random.Random(7)
    digest = TDigest(compression=200)
    digest.add_many(rng.gauss(100, 15) for _ in range(20000))
    assert digest.median() == pytest.approx(100, abs=1.5)
    assert digest.quantile(0.75) == pytest.approx(110.1, abs=2.0)
    assert digest.quantile(0.25) == pytest.approx(89.9, abs=2.0)


def test_centroids_sorted_and_weights_sum_to_count():
    digest = TDigest()
    digest.add_many([5, 1, 9, 3, 7] * 100)
    centroids = digest.centroids()
    means = [mean for mean, _ in centroids]
    assert means == sorted(means)
    assert sum(weight for _, weight in centroids) == pytest.approx(digest.count)
