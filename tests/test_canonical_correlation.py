"""Tests for Canonical Correlation Analysis."""

import numpy as np
import pytest

from canonical_correlation.model import CanonicalCorrelationAnalysis


def _two_views(seed=0, n=200, noise=0.3):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2))
    a = np.array([[1.0, 0.2], [0.3, 1.0], [0.8, -0.4], [-0.2, 0.9]])
    b = np.array([[1.0, 0.1], [0.2, 1.0], [0.7, 0.5]])
    x = z @ a.T + rng.normal(scale=noise, size=(n, 4))
    y = z @ b.T + rng.normal(scale=noise, size=(n, 3))
    return x, y


def test_recovers_high_canonical_correlation():
    x, y = _two_views()
    model = CanonicalCorrelationAnalysis(n_components=2).fit(x, y)
    assert model.canonical_correlations_[0] > 0.9
    assert model.canonical_correlations_[1] > 0.8


def test_canonical_variates_are_correlated():
    x, y = _two_views()
    xc, yc = CanonicalCorrelationAnalysis(n_components=2).fit_transform(x, y)
    for j in range(2):
        assert np.corrcoef(xc[:, j], yc[:, j])[0, 1] > 0.8


def test_canonical_variates_have_unit_variance():
    x, y = _two_views()
    xc, yc = CanonicalCorrelationAnalysis(n_components=2).fit_transform(x, y)
    np.testing.assert_allclose(np.std(xc, axis=0), 1.0, atol=0.15)
    np.testing.assert_allclose(np.std(yc, axis=0), 1.0, atol=0.15)


def test_uncorrelated_views_give_low_correlation():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(300, 3))
    y = rng.normal(size=(300, 3))
    model = CanonicalCorrelationAnalysis(n_components=1).fit(x, y)
    assert model.canonical_correlations_[0] < 0.3


def test_perfectly_shared_view_gives_correlation_one():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(100, 1))
    x = np.hstack([z, 0.5 * z])
    y = np.hstack([2 * z, -z])
    model = CanonicalCorrelationAnalysis(n_components=1).fit(x, y)
    assert model.canonical_correlations_[0] > 0.99


def test_score_matches_canonical_correlation():
    x, y = _two_views()
    model = CanonicalCorrelationAnalysis(n_components=2).fit(x, y)
    assert abs(model.score(x, y) - model.canonical_correlations_.mean()) < 0.05


def test_weight_shapes():
    x, y = _two_views()
    model = CanonicalCorrelationAnalysis(n_components=2).fit(x, y)
    assert model.x_weights_.shape == (4, 2)
    assert model.y_weights_.shape == (3, 2)


def test_rejects_mismatched_sample_counts():
    x, y = _two_views()
    with pytest.raises(ValueError, match="samples"):
        CanonicalCorrelationAnalysis().fit(x, y[:50])


def test_rejects_too_many_components():
    x, y = _two_views()
    with pytest.raises(ValueError, match="n_components"):
        CanonicalCorrelationAnalysis(n_components=5).fit(x, y)


def test_rejects_zero_components():
    with pytest.raises(ValueError, match="n_components"):
        CanonicalCorrelationAnalysis(n_components=0)


def test_rejects_negative_reg():
    with pytest.raises(ValueError, match="reg"):
        CanonicalCorrelationAnalysis(reg=-1.0)


def test_rejects_non_finite_values():
    x, y = _two_views()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        CanonicalCorrelationAnalysis().fit(x, y)


def test_transform_rejects_wrong_feature_count():
    x, y = _two_views()
    model = CanonicalCorrelationAnalysis(n_components=1).fit(x, y)
    with pytest.raises(ValueError, match="features"):
        model.transform(x[:, :2], y)
