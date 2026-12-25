"""Tests for quantile_regression (IRLS fits, pinball loss, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from quantile_regression.quantile_regression import (
    QuantileRegressor,
    fit_quantiles,
    pinball_loss,
)


def fan_data(n=600, seed=42):
    """Median y = 1 + 2x, noise scale growing with x."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = 1.0 + 2.0 * x + (0.3 + 0.35 * x) * rng.standard_normal(n)
    return x, y


def test_exact_line_median():
    x = np.linspace(0, 20, 50)
    model = QuantileRegressor(tau=0.5).fit(x, 2.0 * x + 1.0)
    assert model.coef_[0] == pytest.approx(2.0, abs=1e-4)
    assert model.intercept_ == pytest.approx(1.0, abs=1e-4)
    assert model.loss_ == pytest.approx(0.0, abs=1e-8)


def test_exact_line_other_taus():
    x = np.linspace(-5, 5, 40)
    for tau in (0.1, 0.9):
        model = QuantileRegressor(tau=tau).fit(x, -3.0 * x + 7.0)
        assert model.coef_[0] == pytest.approx(-3.0, abs=1e-3)
        assert model.intercept_ == pytest.approx(7.0, abs=1e-3)


def test_noisy_median_recovers_truth_and_coverage():
    x, y = fan_data()
    model = QuantileRegressor(tau=0.5).fit(x, y)
    assert model.coef_[0] == pytest.approx(2.0, abs=0.15)
    assert model.intercept_ == pytest.approx(1.0, abs=0.25)
    coverage = np.mean(y <= model.predict(x))
    assert coverage == pytest.approx(0.5, abs=0.06)


def test_quantile_slopes_fan_out():
    x, y = fan_data()
    models = fit_quantiles(x, y, [0.1, 0.5, 0.9])
    slopes = [models[tau].coef_[0] for tau in (0.1, 0.5, 0.9)]
    assert slopes[0] < slopes[1] < slopes[2]
    width_at_0 = models[0.9].predict([0.0])[0] - models[0.1].predict([0.0])[0]
    width_at_10 = (models[0.9].predict([10.0])[0]
                   - models[0.1].predict([10.0])[0])
    assert width_at_10 > 3 * width_at_0  # band widens with x
    for tau, model in models.items():
        assert np.mean(y <= model.predict(x)) == pytest.approx(tau, abs=0.06)


def test_pinball_loss_known_values():
    # residuals 0 and 10 at tau=0.5 -> (0 + 5) / 2
    assert pinball_loss([0, 10], [0, 0], 0.5) == pytest.approx(2.5)
    # over-predicting by 2 hurts little at tau=0.9, under-predicting a lot
    assert pinball_loss([10], [12], 0.9) == pytest.approx(0.2)
    assert pinball_loss([10], [8], 0.9) == pytest.approx(1.8)
    assert pinball_loss([1, 2], [1, 2], 0.3) == 0.0


def test_pinball_loss_validation():
    for tau in (0, 1, -0.5, 1.5, "0.5", True):
        with pytest.raises(ValueError):
            pinball_loss([1], [1], tau)
    with pytest.raises(ValueError):
        pinball_loss([1, 2], [1], 0.5)
    with pytest.raises(ValueError):
        pinball_loss([], [], 0.5)
    with pytest.raises(ValueError):
        pinball_loss([np.nan], [1], 0.5)


def test_tau_validation_in_constructor():
    for tau in (0, 1, -0.1, 1.1, "0.5", True, None, np.nan, np.inf):
        with pytest.raises(ValueError):
            QuantileRegressor(tau=tau)
    for kwargs in ({"max_iter": 0}, {"max_iter": 2.5}, {"tol": 0},
                   {"tol": -1}, {"fit_intercept": "yes"}):
        with pytest.raises(ValueError):
            QuantileRegressor(**kwargs)


def test_median_robust_to_outlier():
    x = np.arange(50, dtype=float)
    y = x.copy()
    y[25] = 1000.0  # one huge outlier; OLS intercept would jump ~20
    model = QuantileRegressor(tau=0.5).fit(x, y)
    assert model.coef_[0] == pytest.approx(1.0, abs=0.05)
    assert model.intercept_ == pytest.approx(0.0, abs=1.0)


def test_multiple_features_exact():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 2))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 5.0
    model = QuantileRegressor(tau=0.5).fit(X, y)
    assert np.allclose(model.coef_, [3.0, -2.0], atol=1e-3)
    assert model.intercept_ == pytest.approx(5.0, abs=1e-3)
    assert model.predict(X[:4]).shape == (4,)


def test_1d_and_2d_x_agree():
    x, y = fan_data(n=200, seed=1)
    flat = QuantileRegressor(tau=0.5).fit(x, y)
    column = QuantileRegressor(tau=0.5).fit(x.reshape(-1, 1), y)
    assert flat.coef_[0] == pytest.approx(column.coef_[0])
    assert flat.predict([3.0]).shape == (1,)
    assert np.allclose(flat.predict(x[:5]), column.predict(x[:5, None]))


def test_no_intercept():
    x = np.linspace(1, 10, 30)
    model = QuantileRegressor(tau=0.5, fit_intercept=False).fit(x, 3.0 * x)
    assert model.coef_[0] == pytest.approx(3.0, abs=1e-3)
    assert model.intercept_ == 0.0


def test_predict_before_fit_and_feature_mismatch():
    with pytest.raises(ValueError):
        QuantileRegressor().predict([1.0, 2.0])
    model = QuantileRegressor().fit(np.ones((10, 2)), np.arange(10.0))
    with pytest.raises(ValueError):
        model.predict(np.ones((3, 3)))
    with pytest.raises(ValueError):
        model.predict(np.ones((3, 1)))


def test_data_validation():
    x = np.arange(10, dtype=float)
    y = 2.0 * x
    bad_calls = [
        lambda: QuantileRegressor().fit(x, y[:-1]),          # length clash
        lambda: QuantileRegressor().fit(np.full(10, np.nan), y),
        lambda: QuantileRegressor().fit(x, np.full(10, np.inf)),
        lambda: QuantileRegressor().fit(x, y.reshape(-1, 1)),  # y not 1-D
        lambda: QuantileRegressor().fit(np.zeros((5, 2, 2)), np.zeros(5)),
        lambda: QuantileRegressor().fit([], []),              # empty
        lambda: QuantileRegressor().fit([[1.0, 2.0]], [3.0]),  # too few rows
        lambda: QuantileRegressor().fit("abc", y),
    ]
    for call in bad_calls:
        with pytest.raises(ValueError):
            call()


def test_fit_quantiles_api_and_validation():
    x, y = fan_data(n=150, seed=2)
    models = fit_quantiles(x, y, [0.25, 0.75])
    assert set(models) == {0.25, 0.75}
    assert all(isinstance(m, QuantileRegressor) for m in models.values())
    assert models[0.25].tau == 0.25
    for bad_taus in ([], [0.5, 0.5], [0.0], [1.2], "0.5", None):
        with pytest.raises(ValueError):
            fit_quantiles(x, y, bad_taus)


def test_score_and_loss_attribute():
    x, y = fan_data(n=200, seed=3)
    model = QuantileRegressor(tau=0.5)
    assert model.fit(x, y) is model
    assert model.loss_ == pytest.approx(model.score(x, y))
    assert model.score(x, y) == pytest.approx(
        pinball_loss(y, model.predict(x), 0.5))
    # The fitted line beats a shifted version of itself on pinball loss.
    shifted = pinball_loss(y, model.predict(x) + 2.0, 0.5)
    assert model.loss_ < shifted
    assert model.n_iter_ >= 1


def test_constant_target():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 5, 100)
    for tau in (0.2, 0.8):
        model = QuantileRegressor(tau=tau).fit(x, np.full(100, 4.0))
        assert model.coef_[0] == pytest.approx(0.0, abs=1e-3)
        assert model.intercept_ == pytest.approx(4.0, abs=1e-3)
