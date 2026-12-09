import numpy as np
import pytest
from tweedie_regressor.tweedie import TweedieRegressor, tweedie_deviance

TRUE = np.array([0.8, -0.4, 0.3])


def make_gamma(seed=0, n=400):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    mu = np.exp(0.5 + X @ TRUE)
    y = rng.gamma(shape=4.0, scale=mu / 4.0)
    return X, y, mu


def test_gamma_recovers_coefs():
    X, y, _ = make_gamma()
    m = TweedieRegressor(power=2.0).fit(X, y)
    assert np.allclose(m.coef_, TRUE, atol=0.15)
    assert m.intercept_ == pytest.approx(0.5, abs=0.15)
    assert m.score(X, y) > 0.6


def test_positive_predictions():
    X, y, _ = make_gamma()
    for power in (1.5, 2.0, 3.0):
        m = TweedieRegressor(power=power).fit(X, y)
        assert np.all(m.predict(X) > 0)
        assert np.all(m.predict(np.full((5, 3), -8.0)) > 0)


def test_power_zero_is_least_squares():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 3.0 + rng.normal(scale=0.2, size=200)
    m = TweedieRegressor(power=0.0, alpha=0.0).fit(X, y)
    design = np.column_stack([np.ones(len(X)), X])
    ols, *_ = np.linalg.lstsq(design, y, rcond=None)
    assert np.allclose(m.intercept_, ols[0], atol=1e-6)
    assert np.allclose(m.coef_, ols[1:], atol=1e-6)


def test_power_three_inverse_gaussian_data():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 3))
    mu = np.exp(0.3 + X @ TRUE)
    # Inverse Gaussian via Wald sampling trick.
    lam = 5.0
    nu = rng.normal(size=len(mu))
    w = mu + mu ** 2 * nu ** 2 / (2 * lam) \
        - mu / (2 * lam) * np.sqrt(4 * mu * lam * nu ** 2 + mu ** 2 * nu ** 4)
    y = np.where(rng.uniform(size=len(mu)) <= mu / (mu + w), w, mu ** 2 / w)
    m = TweedieRegressor(power=3.0).fit(X, y)
    assert np.allclose(m.coef_, TRUE, atol=0.25)
    assert np.all(m.predict(X) > 0)


def test_compound_poisson_power_with_zeros():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 3))
    mu = np.exp(0.2 + X @ TRUE)
    y = rng.poisson(mu * 2) / 2.0          # includes zeros
    assert np.any(y == 0)
    m = TweedieRegressor(power=1.5).fit(X, y)
    assert np.all(m.predict(X) > 0)
    assert m.score(X, y) > 0.3


def test_deviance_decreases_and_is_finite():
    X, y, _ = make_gamma()
    m = TweedieRegressor(power=2.0).fit(X, y)
    assert np.isfinite(m.deviance_) and m.deviance_ > 0
    assert m.deviance_history_[-1] <= m.deviance_history_[0] + 1e-9


def test_deviance_zero_at_perfect_fit():
    y = np.array([1.0, 2.0, 4.0])
    for power in (0.0, 1.5, 2.0, 3.0):
        assert tweedie_deviance(y, y, power) == pytest.approx(0.0, abs=1e-12)


def test_deviance_positive_when_off():
    y = np.array([1.0, 2.0, 4.0])
    assert tweedie_deviance(y, y * 1.5, 2.0) > 0
    with pytest.raises(ValueError):
        tweedie_deviance(y, -y, 2.0)


def test_predict_shape_and_intercept_only_signal():
    X, y, _ = make_gamma()
    m = TweedieRegressor(power=2.0).fit(X, y)
    assert m.predict(X[:9]).shape == (9,)
    const = TweedieRegressor(power=2.0).fit(np.zeros((50, 2)),
                                            np.full(50, 2.5))
    assert np.allclose(const.predict(np.zeros((3, 2))), 2.5, atol=1e-4)


def test_converges_before_max_iter():
    X, y, _ = make_gamma()
    m = TweedieRegressor(power=2.0, max_iter=100).fit(X, y)
    assert m.n_iter_ < 100


def test_invalid_hyperparams():
    for kwargs in ({"power": 1.0}, {"power": -0.5}, {"power": 3.5},
                   {"alpha": -1}, {"max_iter": 0}, {"tol": 0}):
        with pytest.raises(ValueError):
            TweedieRegressor(**kwargs)


def test_invalid_target_values():
    X, y, _ = make_gamma()
    bad = y.copy(); bad[0] = -1.0
    with pytest.raises(ValueError):
        TweedieRegressor(power=2.0).fit(X, bad)
    zero = y.copy(); zero[0] = 0.0
    with pytest.raises(ValueError):
        TweedieRegressor(power=2.0).fit(X, zero)
    with pytest.raises(ValueError):
        TweedieRegressor(power=3.0).fit(X, zero)


def test_invalid_inputs():
    X, y, _ = make_gamma()
    with pytest.raises(ValueError):
        TweedieRegressor().fit(X.ravel(), y)
    with pytest.raises(ValueError):
        TweedieRegressor().fit(X, y[:-1])
    with pytest.raises(ValueError):
        TweedieRegressor().fit(np.full_like(X, np.nan), y)


def test_predict_before_fit_and_wrong_features():
    X, y, _ = make_gamma()
    with pytest.raises(ValueError):
        TweedieRegressor().predict(X)
    m = TweedieRegressor(power=2.0).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(np.zeros((3, 7)))
