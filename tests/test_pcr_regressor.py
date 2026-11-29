import numpy as np
import pytest

from pcr_regressor.model import PCRRegressor


def _data(seed=42, n=200):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, size=n)
    x2 = x1 + rng.normal(0, 0.1, size=n)
    x3 = 2.0 * x1 + rng.normal(0, 0.1, size=n)
    X = np.column_stack([x1, x2, x3])
    y = 3.0 * x1 + rng.normal(0, 0.3, size=n)
    return X, y


def test_high_r2_with_one_component():
    X, y = _data()
    m = PCRRegressor(n_components=1).fit(X, y)
    assert m.score(X, y) > 0.95


def test_first_component_dominates_variance():
    X, y = _data()
    m = PCRRegressor(n_components=3).fit(X, y)
    assert m.explained_variance_ratio_[0] > 0.99
    assert abs(float(np.sum(m.explained_variance_ratio_)) - 1.0) < 1e-9


def test_components_shape_and_orthonormal():
    X, y = _data()
    m = PCRRegressor(n_components=2).fit(X, y)
    assert m.components_.shape == (2, 3)
    assert np.allclose(m.components_ @ m.components_.T, np.eye(2), atol=1e-10)


def test_transform_shape():
    X, y = _data()
    m = PCRRegressor(n_components=2).fit(X, y)
    Z = m.transform(X)
    assert Z.shape == (len(y), 2)


def test_transform_scores_uncorrelated():
    X, y = _data()
    m = PCRRegressor(n_components=3).fit(X, y)
    Z = m.transform(X)
    corr = np.corrcoef(Z.T)
    off = corr - np.eye(3)
    assert np.all(np.abs(off) < 1e-8)


def test_more_components_never_hurt_training_r2_much():
    X, y = _data()
    r2s = [PCRRegressor(n_components=k).fit(X, y).score(X, y) for k in (1, 2, 3)]
    assert r2s[2] >= r2s[0] - 1e-9


def test_all_components_matches_ols():
    X, y = _data()
    m = PCRRegressor(n_components=3).fit(X, y)
    Xc = X - np.mean(X, axis=0)
    coef, _, _, _ = np.linalg.lstsq(Xc, y - np.mean(y), rcond=None)
    assert np.allclose(m.coef_, coef, atol=1e-8)


def test_invalid_n_components():
    with pytest.raises(ValueError):
        PCRRegressor(n_components=0)
    X, y = _data()
    with pytest.raises(ValueError, match="exceeds"):
        PCRRegressor(n_components=4).fit(X, y)


def test_predict_before_fit_raises():
    X, _ = _data()
    with pytest.raises(ValueError, match="not fitted"):
        PCRRegressor().predict(X)


def test_length_mismatch_raises():
    X, y = _data()
    with pytest.raises(ValueError, match="inconsistent lengths"):
        PCRRegressor().fit(X, y[:-1])


def test_wrong_feature_count_raises():
    X, y = _data()
    m = PCRRegressor(n_components=1).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.zeros((5, 2)))


def test_constant_X_raises():
    X = np.ones((20, 3))
    y = np.arange(20, dtype=float)
    with pytest.raises(ValueError, match="zero variance"):
        PCRRegressor().fit(X, y)


def test_no_intercept_mode():
    rng = np.random.default_rng(3)
    x1 = rng.normal(0, 1, size=100)
    X = np.column_stack([x1, x1 + rng.normal(0, 0.1, size=100)])
    y = 2.0 * x1 + rng.normal(0, 0.1, size=100)
    m = PCRRegressor(n_components=1, fit_intercept=False).fit(X, y)
    assert m.intercept_ == 0.0
    assert m.score(X, y) > 0.9


def test_score_matches_manual_r2():
    X, y = _data()
    m = PCRRegressor(n_components=1).fit(X, y)
    pred = m.predict(X)
    manual = 1 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
    assert abs(m.score(X, y) - manual) < 1e-12
