"""Tests for the Mixture of Experts regressor."""

import numpy as np
import pytest

from mixture_of_experts.model import MixtureOfExpertsRegressor


def _piecewise(seed=0, n=200, noise=0.2):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=(n, 1))
    y = np.where(x[:, 0] < 0, 2 * x[:, 0] + 1, -x[:, 0] + 3)
    return x, y + rng.normal(scale=noise, size=n)


def test_fits_piecewise_data_well():
    x, y = _piecewise()
    model = MixtureOfExpertsRegressor(n_experts=2, random_state=0).fit(x, y)
    assert model.score(x, y) > 0.9


def test_beats_single_linear_regression():
    x, y = _piecewise()
    model = MixtureOfExpertsRegressor(n_experts=2, random_state=0).fit(x, y)
    xb = np.hstack([np.ones((len(y), 1)), x])
    w, *_ = np.linalg.lstsq(xb, y, rcond=None)
    base_r2 = 1 - np.sum((y - xb @ w) ** 2) / np.sum((y - y.mean()) ** 2)
    assert model.score(x, y) > base_r2 + 0.2


def test_gating_routes_left_and_right():
    x, y = _piecewise()
    model = MixtureOfExpertsRegressor(n_experts=2, random_state=0).fit(x, y)
    xb = np.hstack([np.ones((2, 1)), np.array([[-2.0], [2.0]])])
    gate = model._softmax(xb @ model.gating_coef_)
    # The two far-apart points should be routed mostly to different experts.
    assert np.argmax(gate[0]) != np.argmax(gate[1])


def test_single_expert_matches_linear_fit():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 2))
    y = 3 * x[:, 0] - 2 * x[:, 1] + rng.normal(scale=0.1, size=100)
    model = MixtureOfExpertsRegressor(n_experts=1, random_state=0).fit(x, y)
    assert model.score(x, y) > 0.95


def test_expert_coef_shapes():
    x, y = _piecewise()
    model = MixtureOfExpertsRegressor(n_experts=3, random_state=0).fit(x, y)
    assert model.expert_coef_.shape == (3, 2)
    assert model.gating_coef_.shape == (2, 3)
    assert model.sigma_ > 0


def test_deterministic_with_seed():
    x, y = _piecewise()
    m1 = MixtureOfExpertsRegressor(n_experts=2, random_state=7).fit(x, y)
    m2 = MixtureOfExpertsRegressor(n_experts=2, random_state=7).fit(x, y)
    np.testing.assert_allclose(m1.predict(x), m2.predict(x))


def test_rejects_zero_experts():
    with pytest.raises(ValueError, match="n_experts"):
        MixtureOfExpertsRegressor(n_experts=0)


def test_rejects_non_positive_learning_rate():
    with pytest.raises(ValueError, match="learning_rate"):
        MixtureOfExpertsRegressor(learning_rate=0)


def test_rejects_negative_reg():
    with pytest.raises(ValueError, match="reg"):
        MixtureOfExpertsRegressor(reg=-1.0)


def test_rejects_mismatched_lengths():
    x, y = _piecewise()
    with pytest.raises(ValueError, match="samples"):
        MixtureOfExpertsRegressor().fit(x, y[:10])


def test_rejects_non_finite_values():
    x, y = _piecewise()
    x[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        MixtureOfExpertsRegressor().fit(x, y)


def test_predict_rejects_wrong_feature_count():
    x, y = _piecewise()
    model = MixtureOfExpertsRegressor(n_experts=2, random_state=0).fit(x, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((2, 3)))
