import numpy as np
import pytest
from elastic_net_cv.elastic_net_cv import ElasticNetCV


def make_data(seed=0, n=200, p=15):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    true = np.zeros(p)
    true[[0, 3, 7, 11]] = [3.0, -2.0, 1.5, 2.5]
    y = X @ true + 4.0 + rng.normal(scale=1.0, size=n)
    return X, y, true


def test_high_r2_and_coef_recovery():
    X, y, true = make_data()
    m = ElasticNetCV().fit(X, y)
    assert m.score(X, y) > 0.9
    assert np.allclose(m.coef_[[0, 3, 7, 11]], true[[0, 3, 7, 11]], atol=0.5)
    assert m.intercept_ == pytest.approx(4.0, abs=0.5)


def test_sparsity_with_high_l1():
    X, y, _ = make_data()
    m = ElasticNetCV(l1_ratio=0.95).fit(X, y)
    noise_coefs = np.delete(m.coef_, [0, 3, 7, 11])
    assert np.sum(np.abs(noise_coefs) < 0.05) >= 8


def test_best_alpha_from_grid():
    X, y, _ = make_data()
    alphas = np.logspace(-2, 1, 10)
    m = ElasticNetCV(alphas=alphas).fit(X, y)
    assert m.best_alpha_ in alphas
    assert m.cv_results_["mean_mse"].shape == (1, 10)


def test_l1_ratio_grid():
    X, y, _ = make_data()
    m = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9]).fit(X, y)
    assert m.best_l1_ratio_ in (0.1, 0.5, 0.9)
    assert m.cv_results_["mean_mse"].shape == (3, len(m.alphas))
    best = m.cv_results_["mean_mse"].min()
    r = list(m.cv_results_["l1_ratios"]).index(m.best_l1_ratio_)
    a = list(m.cv_results_["alphas"]).index(m.best_alpha_)
    assert m.cv_results_["mean_mse"][r, a] == pytest.approx(best)


def test_scale_invariance():
    X, y, _ = make_data()
    m1 = ElasticNetCV(random_state=0).fit(X, y)
    X_scaled = X.copy()
    X_scaled[:, 0] *= 100.0
    m2 = ElasticNetCV(random_state=0).fit(X_scaled, y)
    assert np.allclose(m1.predict(X[:10]), m2.predict(X_scaled[:10]), atol=0.2)
    assert m2.coef_[0] == pytest.approx(m1.coef_[0] / 100.0, rel=0.2)


def test_ridge_end_of_spectrum_dense():
    X, y, _ = make_data()
    m = ElasticNetCV(l1_ratio=0.0).fit(X, y)
    assert np.all(m.coef_ != 0.0)
    assert m.score(X, y) > 0.9


def test_large_alpha_shrinks_to_zero():
    X, y, _ = make_data()
    m = ElasticNetCV(alphas=[1e6], l1_ratio=0.5).fit(X, y)
    assert np.allclose(m.coef_, 0.0, atol=1e-6)
    assert m.intercept_ == pytest.approx(y.mean(), abs=1e-6)


def test_deterministic_with_seed():
    X, y, _ = make_data()
    a = ElasticNetCV(random_state=3).fit(X, y)
    b = ElasticNetCV(random_state=3).fit(X, y)
    assert a.best_alpha_ == b.best_alpha_
    assert np.allclose(a.coef_, b.coef_)


def test_no_shuffle_cv():
    X, y, _ = make_data()
    m = ElasticNetCV(shuffle=False, cv=4).fit(X, y)
    assert m.score(X, y) > 0.9


def test_held_out_generalisation():
    X, y, _ = make_data(seed=5, n=300)
    m = ElasticNetCV().fit(X[:200], y[:200])
    assert m.score(X[200:], y[200:]) > 0.85


def test_rejects_bad_hyperparams():
    with pytest.raises(ValueError):
        ElasticNetCV(alphas=[0.0, 1.0])
    with pytest.raises(ValueError):
        ElasticNetCV(alphas=[])
    with pytest.raises(ValueError):
        ElasticNetCV(l1_ratio=1.5)
    with pytest.raises(ValueError):
        ElasticNetCV(cv=1)


def test_cv_exceeds_samples():
    X, y, _ = make_data(n=10)
    with pytest.raises(ValueError, match="exceeds"):
        ElasticNetCV(cv=11).fit(X, y)


def test_rejects_bad_shapes():
    X, y, _ = make_data()
    with pytest.raises(ValueError):
        ElasticNetCV().fit(X, y[:-1])
    with pytest.raises(ValueError):
        ElasticNetCV().fit(X.ravel(), y)


def test_predict_before_fit_and_mismatch():
    with pytest.raises(ValueError, match="not fitted"):
        ElasticNetCV().predict(np.ones((2, 3)))
    X, y, _ = make_data()
    m = ElasticNetCV().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 3)))


def test_constant_feature_handled():
    X, y, _ = make_data()
    X = np.column_stack([X, np.ones(len(X))])
    m = ElasticNetCV().fit(X, y)
    assert m.coef_[-1] == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.isfinite(m.predict(X)))
