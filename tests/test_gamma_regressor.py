import numpy as np
import pytest
from gamma_regressor.gamma_regressor import GammaRegressor


def make_data(seed=0, n=500):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    true = np.array([0.5, -0.3, 0.2])
    mu = np.exp(X @ true + 1.0)
    y = rng.gamma(shape=4.0, scale=mu / 4.0)
    return X, y, true


def test_coef_recovery():
    X, y, true = make_data()
    m = GammaRegressor().fit(X, y)
    assert np.allclose(m.coef_, true, atol=0.1)
    assert m.intercept_ == pytest.approx(1.0, abs=0.1)


def test_predictions_positive():
    X, y, _ = make_data()
    m = GammaRegressor().fit(X, y)
    assert np.all(m.predict(X) > 0)
    assert np.all(m.predict(-10 * np.ones((3, 3))) > 0)


def test_score_reasonable():
    X, y, _ = make_data()
    assert GammaRegressor().fit(X, y).score(X, y) > 0.4


def test_deviance_beats_mean_model():
    X, y, _ = make_data()
    m = GammaRegressor().fit(X, y)
    mean_dev = 2.0 * np.mean(-np.log(y / y.mean()) + (y - y.mean()) / y.mean())
    assert 0 <= m.deviance(X, y) < mean_dev


def test_dispersion_near_true():
    X, y, _ = make_data()
    m = GammaRegressor().fit(X, y)
    assert m.dispersion_ == pytest.approx(0.25, abs=0.08)


def test_multiplicative_effect():
    X, y, _ = make_data()
    m = GammaRegressor().fit(X, y)
    base = m.predict(np.zeros((1, 3)))[0]
    bumped = m.predict(np.array([[1.0, 0.0, 0.0]]))[0]
    assert bumped / base == pytest.approx(np.exp(m.coef_[0]), rel=1e-9)


def test_alpha_shrinks_coefs():
    X, y, _ = make_data()
    plain = GammaRegressor().fit(X, y)
    penalised = GammaRegressor(alpha=1.0).fit(X, y)
    assert np.linalg.norm(penalised.coef_) < np.linalg.norm(plain.coef_)


def test_converges_quickly():
    X, y, _ = make_data()
    m = GammaRegressor().fit(X, y)
    assert 1 <= m.n_iter_ < 50


def test_rejects_non_positive_y():
    X, y, _ = make_data()
    y[0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        GammaRegressor().fit(X, y)
    y[0] = -1.0
    with pytest.raises(ValueError):
        GammaRegressor().fit(X, y)


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        GammaRegressor().fit(np.ones(5), np.ones(5))
    with pytest.raises(ValueError):
        GammaRegressor().fit(np.ones((5, 2)), np.ones(4))


def test_rejects_non_finite():
    X, y, _ = make_data()
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        GammaRegressor().fit(X, y)


def test_predict_before_fit():
    with pytest.raises(ValueError, match="not fitted"):
        GammaRegressor().predict(np.ones((2, 3)))


def test_feature_mismatch():
    X, y, _ = make_data()
    m = GammaRegressor().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 2)))


def test_bad_hyperparams():
    with pytest.raises(ValueError):
        GammaRegressor(alpha=-1.0)
    with pytest.raises(ValueError):
        GammaRegressor(max_iter=0)
    with pytest.raises(ValueError):
        GammaRegressor(tol=0.0)


def test_constant_feature_ok():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(100), rng.normal(size=100)])
    y = rng.gamma(shape=2.0, scale=np.exp(0.5 * X[:, 1]) / 2.0)
    m = GammaRegressor(alpha=0.01).fit(X, y)
    assert np.all(np.isfinite(m.predict(X)))
