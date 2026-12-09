import numpy as np
import pytest
from orthogonal_matching_pursuit.omp import OrthogonalMatchingPursuit


def make_data(seed=0, n=100, p=20, noise=0.2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    true = np.zeros(p)
    true[[2, 9, 15]] = [4.0, -3.0, 2.0]
    y = X @ true + 1.0 + rng.normal(scale=noise, size=n)
    return X, y, true


def test_recovers_support_and_coefs():
    X, y, true = make_data()
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=3).fit(X, y)
    assert set(m.active_set_) == {2, 9, 15}
    assert np.allclose(m.coef_[[2, 9, 15]], true[[2, 9, 15]], atol=0.2)
    assert m.intercept_ == pytest.approx(1.0, abs=0.2)
    assert m.score(X, y) > 0.99


def test_sparsity_exact():
    X, y, _ = make_data()
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=3).fit(X, y)
    assert np.count_nonzero(m.coef_) == 3
    assert m.n_iter_ == 3


def test_residual_norms_decrease():
    X, y, _ = make_data()
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=6).fit(X, y)
    assert len(m.residual_norms_) == 7
    assert np.all(np.diff(m.residual_norms_) < 0)


def test_residual_orthogonal_to_active():
    X, y, _ = make_data()
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=3).fit(X, y)
    resid = y - m.predict(X)
    Xc = X - X.mean(axis=0)
    assert np.allclose(Xc[:, m.active_set_].T @ resid, 0.0, atol=1e-8)


def test_tol_stops_early():
    X, y, _ = make_data(noise=0.0)
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=10, tol=1e-8).fit(X, y)
    assert m.n_iter_ == 3
    assert np.allclose(m.predict(X), y, atol=1e-8)


def test_more_coefs_not_worse():
    X, y, _ = make_data()
    r2_2 = OrthogonalMatchingPursuit(n_nonzero_coefs=2).fit(X, y).score(X, y)
    r2_5 = OrthogonalMatchingPursuit(n_nonzero_coefs=5).fit(X, y).score(X, y)
    assert r2_5 >= r2_2


def test_first_pick_strongest():
    X, y, _ = make_data()
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=1).fit(X, y)
    assert m.active_set_[0] == 2


def test_predict_shape_and_finite():
    X, y, _ = make_data()
    pred = OrthogonalMatchingPursuit(n_nonzero_coefs=3).fit(X, y).predict(X[:5])
    assert pred.shape == (5,) and np.all(np.isfinite(pred))


def test_scaled_feature_still_selected():
    X, y, _ = make_data()
    X2 = X.copy(); X2[:, 2] *= 0.001
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=3).fit(X2, y)
    assert set(m.active_set_) == {2, 9, 15}
    assert m.coef_[2] == pytest.approx(4000.0, rel=0.05)


def test_constant_column_never_selected():
    X, y, _ = make_data()
    X[:, 0] = 7.0
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=5).fit(X, y)
    assert 0 not in m.active_set_
    assert m.coef_[0] == 0.0


def test_invalid_hyperparams():
    with pytest.raises(ValueError):
        OrthogonalMatchingPursuit(n_nonzero_coefs=0)
    with pytest.raises(ValueError):
        OrthogonalMatchingPursuit(tol=-1.0)


def test_invalid_inputs():
    X, y, _ = make_data()
    with pytest.raises(ValueError):
        OrthogonalMatchingPursuit().fit(X.ravel(), y)
    with pytest.raises(ValueError):
        OrthogonalMatchingPursuit().fit(X, y[:-1])
    with pytest.raises(ValueError):
        OrthogonalMatchingPursuit().fit(np.full_like(X, np.nan), y)


def test_predict_before_fit_and_wrong_features():
    X, y, _ = make_data()
    with pytest.raises(ValueError):
        OrthogonalMatchingPursuit().predict(X)
    m = OrthogonalMatchingPursuit(n_nonzero_coefs=2).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(np.zeros((3, 5)))
