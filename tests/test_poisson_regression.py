"""Tests for poisson_regression."""
import numpy as np
import pytest

from poisson_regression.model import PoissonRegressor


def make_data(seed=42, n=400):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, 2))
    exposure = rng.uniform(0.5, 2.0, size=n)
    eta = 0.5 + 0.8 * X[:, 0] - 0.4 * X[:, 1] + np.log(exposure)
    y = rng.poisson(np.exp(eta))
    return X, y, exposure


def test_recovers_true_coefficients():
    X, y, exposure = make_data()
    m = PoissonRegressor().fit(X, y, exposure=exposure)
    assert abs(m.intercept_ - 0.5) < 0.15
    assert abs(m.coef_[0] - 0.8) < 0.15
    assert abs(m.coef_[1] - (-0.4)) < 0.15


def test_predictions_nonnegative_and_close_to_mean():
    X, y, exposure = make_data()
    m = PoissonRegressor().fit(X, y, exposure=exposure)
    preds = m.predict(X, exposure=exposure)
    assert np.all(preds > 0)
    assert abs(preds.mean() - y.mean()) < 0.1


def test_exposure_scales_predictions():
    X, y, exposure = make_data()
    m = PoissonRegressor().fit(X, y, exposure=exposure)
    p1 = m.predict(X[:5], exposure=np.ones(5))
    p2 = m.predict(X[:5], exposure=np.full(5, 2.0))
    assert np.allclose(p2, 2 * p1)


def test_predict_rate_matches_unit_exposure():
    X, y, exposure = make_data()
    m = PoissonRegressor().fit(X, y, exposure=exposure)
    assert np.allclose(m.predict_rate(X[:5]),
                       m.predict(X[:5], exposure=np.ones(5)))


def test_deviance_and_score():
    X, y, exposure = make_data()
    m = PoissonRegressor().fit(X, y, exposure=exposure)
    assert m.deviance_ > 0
    assert m.deviance_ < 2 * len(y)  # roughly chi-square scale
    score = m.score(X, y, exposure=exposure)
    assert 0.0 < score < 1.0


def test_no_exposure_needed():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(300, 1))
    y = rng.poisson(np.exp(0.3 + 0.6 * X[:, 0]))
    m = PoissonRegressor().fit(X, y)
    assert abs(m.coef_[0] - 0.6) < 0.2


def test_no_intercept():
    X, y, exposure = make_data()
    m = PoissonRegressor(fit_intercept=False).fit(X, y, exposure=exposure)
    assert m.intercept_ == 0.0
    assert m.coef_.shape == (2,)


def test_negative_counts_rejected():
    X = np.zeros((5, 1))
    with pytest.raises(ValueError):
        PoissonRegressor().fit(X, np.array([1, -1, 2, 0, 3]))


def test_noninteger_counts_rejected():
    X = np.zeros((5, 1))
    with pytest.raises(ValueError):
        PoissonRegressor().fit(X, np.array([1.5, 2, 0, 1, 3]))


def test_bad_exposure_rejected():
    X, y, _ = make_data()
    with pytest.raises(ValueError):
        PoissonRegressor().fit(X, y, exposure=np.zeros(len(y)))
    with pytest.raises(ValueError):
        PoissonRegressor().fit(X, y, exposure=np.ones(len(y) - 1))


def test_all_zero_y_rejected():
    X = np.zeros((5, 1))
    with pytest.raises(ValueError):
        PoissonRegressor().fit(X, np.zeros(5))


def test_predict_before_fit_raises():
    with pytest.raises(ValueError):
        PoissonRegressor().predict(np.zeros((2, 1)))
