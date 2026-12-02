"""Tests for the Passive-Aggressive regressor."""

import numpy as np
import pytest

from passive_aggressive_regressor.model import PassiveAggressiveRegressor


def _linear(seed=0, n=200, noise=0.3):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    y = 3 * x[:, 0] - 2 * x[:, 1] + 1 + rng.normal(scale=noise, size=n)
    return x, y


def test_pa1_fits_linear_data():
    x, y = _linear()
    model = PassiveAggressiveRegressor(random_state=0).fit(x, y)
    assert model.score(x, y) > 0.9


def test_pa2_fits_linear_data():
    x, y = _linear()
    model = PassiveAggressiveRegressor(
        loss="squared_epsilon_insensitive", random_state=0
    ).fit(x, y)
    assert model.score(x, y) > 0.9


def test_recovers_true_coefficients():
    x, y = _linear(noise=0.05)
    model = PassiveAggressiveRegressor(
        C=1.0, epsilon=0.01, random_state=0
    ).fit(x, y)
    np.testing.assert_allclose(model.coef_, [3.0, -2.0], atol=0.3)
    assert abs(model.intercept_ - 1.0) < 0.3


def test_no_update_within_epsilon():
    # Weights already reproduce the data exactly: every error is 0, which
    # is inside epsilon, so a pass over the data must not move them.
    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([4.0, -1.0, 2.0])  # 3*x0 - 2*x1 + 1
    model = PassiveAggressiveRegressor(C=1.0, epsilon=0.1)
    model.coef_ = np.array([3.0, -2.0])
    model.intercept_ = 1.0
    model.n_features_in_ = 2
    model.n_iter_ = 0
    model.partial_fit(x, y)
    np.testing.assert_allclose(model.coef_, [3.0, -2.0])
    assert model.intercept_ == 1.0


def test_partial_fit_learns_online():
    x, y = _linear()
    model = PassiveAggressiveRegressor(random_state=0)
    for _ in range(20):
        model.partial_fit(x, y)
    assert model.score(x, y) > 0.9


def test_zero_feature_vector_does_not_crash():
    x = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = np.array([1.0, 4.0, -1.0])
    model = PassiveAggressiveRegressor(random_state=0).fit(x, y)
    assert np.all(np.isfinite(model.predict(x)))


def test_fit_intercept_false():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(100, 2))
    y = 2 * x[:, 0] + rng.normal(scale=0.1, size=100)
    model = PassiveAggressiveRegressor(
        fit_intercept=False, random_state=0
    ).fit(x, y)
    assert model.intercept_ == 0.0
    assert model.score(x, y) > 0.9


def test_rejects_non_positive_c():
    with pytest.raises(ValueError, match="C must be"):
        PassiveAggressiveRegressor(C=0)


def test_rejects_negative_epsilon():
    with pytest.raises(ValueError, match="epsilon"):
        PassiveAggressiveRegressor(epsilon=-0.1)


def test_rejects_bad_loss():
    with pytest.raises(ValueError, match="loss"):
        PassiveAggressiveRegressor(loss="hinge")


def test_rejects_mismatched_lengths():
    x, y = _linear()
    with pytest.raises(ValueError, match="samples"):
        PassiveAggressiveRegressor().fit(x, y[:10])


def test_rejects_non_finite_values():
    x, y = _linear()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        PassiveAggressiveRegressor().fit(x, y)


def test_predict_rejects_wrong_feature_count():
    x, y = _linear()
    model = PassiveAggressiveRegressor(random_state=0).fit(x, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((2, 5)))


def test_deterministic_with_seed():
    x, y = _linear()
    m1 = PassiveAggressiveRegressor(random_state=7).fit(x, y)
    m2 = PassiveAggressiveRegressor(random_state=7).fit(x, y)
    np.testing.assert_allclose(m1.predict(x), m2.predict(x))
