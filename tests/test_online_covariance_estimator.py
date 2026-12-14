"""Tests for the online (Welford) covariance estimator."""

import numpy as np
import pytest

from online_covariance_estimator.online_covariance_estimator import (
    OnlineCovarianceEstimator,
)


def _data(seed=0, n=500):
    rng = np.random.default_rng(seed)
    cov = np.array([[1.0, 0.8, 0.0], [0.8, 2.0, 0.3], [0.0, 0.3, 0.5]])
    return rng.multivariate_normal(mean=[5.0, -2.0, 10.0], cov=cov, size=n)


def test_matches_numpy_streaming():
    X = _data()
    est = OnlineCovarianceEstimator()
    for row in X:
        est.update(row)
    assert est.count_ == len(X)
    np.testing.assert_allclose(est.mean_, X.mean(axis=0), atol=1e-10)
    np.testing.assert_allclose(
        est.covariance_, np.cov(X, rowvar=False), atol=1e-10)
    np.testing.assert_allclose(
        est.correlation_, np.corrcoef(X, rowvar=False), atol=1e-10)


def test_update_batch_partial_fit_and_from_batch_agree():
    X = _data()
    a = OnlineCovarianceEstimator().update_batch(X)
    b = OnlineCovarianceEstimator().partial_fit(X)
    c = OnlineCovarianceEstimator.from_batch(X)
    np.testing.assert_allclose(a.covariance_, b.covariance_)
    np.testing.assert_allclose(a.covariance_, c.covariance_)


def test_population_vs_sample_covariance():
    X = _data(n=100)
    est = OnlineCovarianceEstimator.from_batch(X)
    np.testing.assert_allclose(
        est.population_covariance_,
        est.covariance_ * (len(X) - 1) / len(X))
    np.testing.assert_allclose(
        est.population_covariance_, np.cov(X, rowvar=False, ddof=0), atol=1e-10)
    np.testing.assert_allclose(est.covariance(ddof=0),
                               est.population_covariance_)


def test_variance_and_std():
    X = _data()
    est = OnlineCovarianceEstimator.from_batch(X)
    np.testing.assert_allclose(est.variance_, X.var(axis=0, ddof=1), atol=1e-10)
    np.testing.assert_allclose(est.std_, X.std(axis=0, ddof=1), atol=1e-10)


def test_merge_two_shards_matches_full():
    X = _data()
    merged = (OnlineCovarianceEstimator.from_batch(X[:200])
              .merge(OnlineCovarianceEstimator.from_batch(X[200:])))
    full = OnlineCovarianceEstimator.from_batch(X)
    assert merged.count_ == full.count_
    np.testing.assert_allclose(merged.mean_, full.mean_, atol=1e-10)
    np.testing.assert_allclose(merged.covariance_, full.covariance_, atol=1e-10)


def test_merge_with_empty_and_inputs_unmodified():
    X = _data(n=50)
    est = OnlineCovarianceEstimator.from_batch(X)
    merged = est.merge(OnlineCovarianceEstimator(n_features=3))
    np.testing.assert_allclose(merged.covariance_, est.covariance_)
    assert est.count_ == 50
    both_empty = OnlineCovarianceEstimator().merge(OnlineCovarianceEstimator())
    assert both_empty.count_ == 0


def test_large_offset_numerical_stability():
    # Welford handles huge means where E[x^2] - E[x]^2 cancels badly.
    rng = np.random.default_rng(0)
    X = 1e9 + rng.normal(size=(1000, 2))
    est = OnlineCovarianceEstimator.from_batch(X)
    np.testing.assert_allclose(est.variance_, X.var(axis=0, ddof=1), rtol=1e-6)


def test_single_sample_zero_covariance():
    est = OnlineCovarianceEstimator().update([1.0, 2.0])
    assert est.count_ == 1
    np.testing.assert_allclose(est.mean_, [1.0, 2.0])
    np.testing.assert_allclose(est.covariance_, np.zeros((2, 2)))
    np.testing.assert_allclose(est.correlation_, np.zeros((2, 2)))


def test_constant_feature_correlation_is_zero_not_nan():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=100), np.full(100, 3.0)])
    est = OnlineCovarianceEstimator.from_batch(X)
    assert est.variance_[1] == pytest.approx(0.0)
    assert np.all(np.isfinite(est.correlation_))
    assert est.correlation_[0, 1] == 0.0
    assert est.correlation_[0, 0] == pytest.approx(1.0)


def test_known_small_example():
    est = OnlineCovarianceEstimator.from_batch(
        np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    np.testing.assert_allclose(est.mean_, [3.0, 4.0])
    np.testing.assert_allclose(est.covariance_, [[4.0, 4.0], [4.0, 4.0]])
    np.testing.assert_allclose(est.correlation_, [[1.0, 1.0], [1.0, 1.0]])


def test_fixed_n_features_enforced():
    est = OnlineCovarianceEstimator(n_features=2)
    est.update([1.0, 2.0])
    with pytest.raises(ValueError):
        est.update([1.0, 2.0, 3.0])


def test_invalid_n_features():
    with pytest.raises(ValueError):
        OnlineCovarianceEstimator(n_features=0)
    with pytest.raises(ValueError):
        OnlineCovarianceEstimator(n_features=2.5)


def test_bad_samples_raise():
    est = OnlineCovarianceEstimator()
    with pytest.raises(ValueError):
        est.update([[1.0, 2.0]])           # 2-D single sample
    with pytest.raises(ValueError):
        est.update([1.0, np.nan])
    with pytest.raises(ValueError):
        est.update([])
    with pytest.raises(ValueError):
        est.update_batch(np.zeros(5))      # 1-D batch
    with pytest.raises(ValueError):
        est.update_batch(np.empty((0, 2)))


def test_statistics_before_data_raise():
    est = OnlineCovarianceEstimator(n_features=2)
    with pytest.raises(ValueError):
        _ = est.mean_
    with pytest.raises(ValueError):
        _ = est.covariance_


def test_merge_incompatible_raises():
    a = OnlineCovarianceEstimator.from_batch(np.zeros((5, 2)))
    b = OnlineCovarianceEstimator.from_batch(np.zeros((5, 3)))
    with pytest.raises(ValueError):
        a.merge(b)
    with pytest.raises(ValueError):
        a.merge("not an estimator")


def test_bad_ddof_raises():
    est = OnlineCovarianceEstimator.from_batch(_data(n=10))
    with pytest.raises(ValueError):
        est.covariance(ddof=-1)
    with pytest.raises(ValueError):
        est.covariance(ddof=1.5)
