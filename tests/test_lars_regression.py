import numpy as np
import pytest
from lars_regression.lars import LARSRegressor


def make_data(seed=0, n=120, p=10, noise=0.3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    true = np.zeros(p)
    true[[1, 4, 7]] = [3.0, -2.0, 1.5]
    y = X @ true + 5.0 + rng.normal(scale=noise, size=n)
    return X, y, true


def test_high_r2_and_coef_recovery():
    X, y, true = make_data()
    m = LARSRegressor().fit(X, y)
    assert m.score(X, y) > 0.98
    assert np.allclose(m.coef_[[1, 4, 7]], true[[1, 4, 7]], atol=0.2)
    assert m.intercept_ == pytest.approx(5.0, abs=0.2)


def test_first_active_is_strongest_signal():
    X, y, _ = make_data()
    m = LARSRegressor().fit(X, y)
    assert m.active_set_[0] == 1
    assert set(m.active_set_[:3]) == {1, 4, 7}


def test_coef_path_shape_and_start():
    X, y, _ = make_data()
    m = LARSRegressor().fit(X, y)
    assert m.coef_path_.shape == (10, 11)
    assert np.allclose(m.coef_path_[:, 0], 0.0)
    assert np.allclose(m.coef_path_[:, -1], m.coef_)


def test_alphas_decreasing():
    X, y, _ = make_data()
    m = LARSRegressor().fit(X, y)
    assert np.all(np.diff(m.alphas_) <= 1e-9)
    assert m.alphas_[-1] == pytest.approx(0.0, abs=1e-8)


def test_full_path_equals_ols():
    X, y, _ = make_data()
    m = LARSRegressor().fit(X, y)
    design = np.column_stack([np.ones(len(X)), X])
    ols, *_ = np.linalg.lstsq(design, y, rcond=None)
    assert np.allclose(m.intercept_, ols[0], atol=1e-6)
    assert np.allclose(m.coef_, ols[1:], atol=1e-6)


def test_n_nonzero_coefs_truncates():
    X, y, _ = make_data()
    m = LARSRegressor(n_nonzero_coefs=3).fit(X, y)
    assert len(m.active_set_) == 3
    assert np.count_nonzero(np.abs(m.coef_) > 1e-10) <= 3
    assert m.coef_path_.shape == (10, 4)
    assert m.score(X, y) > 0.97


def test_predict_shape():
    X, y, _ = make_data()
    pred = LARSRegressor().fit(X, y).predict(X[:7])
    assert pred.shape == (7,) and np.all(np.isfinite(pred))


def test_noiseless_exact_fit():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 4))
    y = X @ np.array([1.0, 0.0, -2.0, 0.5]) - 3.0
    m = LARSRegressor().fit(X, y)
    assert np.allclose(m.predict(X), y, atol=1e-8)


def test_offset_and_scale_invariance_of_fit():
    X, y, _ = make_data()
    m1 = LARSRegressor().fit(X, y)
    X2 = X.copy(); X2[:, 0] *= 100.0
    m2 = LARSRegressor().fit(X2, y + 10.0)
    assert np.allclose(m2.predict(X2), m1.predict(X) + 10.0, atol=1e-6)


def test_single_feature():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(40, 1))
    y = 2.0 * X[:, 0] + 1.0
    m = LARSRegressor().fit(X, y)
    assert np.allclose(m.coef_, [2.0], atol=1e-8)
    assert m.intercept_ == pytest.approx(1.0, abs=1e-8)


def test_invalid_hyperparams():
    with pytest.raises(ValueError):
        LARSRegressor(n_nonzero_coefs=0)
    with pytest.raises(ValueError):
        LARSRegressor(eps=-1)


def test_invalid_inputs():
    X, y, _ = make_data()
    with pytest.raises(ValueError):
        LARSRegressor().fit(X.ravel(), y)
    with pytest.raises(ValueError):
        LARSRegressor().fit(X, y[:-1])
    with pytest.raises(ValueError):
        LARSRegressor().fit(np.full_like(X, np.nan), y)
    with pytest.raises(ValueError):
        LARSRegressor().fit(X, np.full(len(y), np.inf))


def test_predict_before_fit_and_wrong_features():
    X, y, _ = make_data()
    with pytest.raises(ValueError):
        LARSRegressor().predict(X)
    m = LARSRegressor().fit(X, y)
    with pytest.raises(ValueError):
        m.predict(np.zeros((3, 5)))
