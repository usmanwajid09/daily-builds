import numpy as np
import pytest
from multioutput_regressor.multioutput_regressor import MultiOutputRidge

TRUE = np.array([[1.0, -0.5, 0.0, 2.0],
                 [0.0, 1.5, -1.0, 0.5],
                 [-2.0, 0.0, 0.5, 0.0]])
INTERCEPT = np.array([3.0, -1.0, 0.5])


def make_data(seed=0, n=400, noise=0.4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    Y = X @ TRUE.T + INTERCEPT + rng.normal(0, noise, (n, 3))
    return X, Y


def test_coef_and_intercept_recovery():
    X, Y = make_data(n=2000)
    m = MultiOutputRidge(alpha=1.0).fit(X, Y)
    assert np.allclose(m.coef_, TRUE, atol=0.08)
    assert np.allclose(m.intercept_, INTERCEPT, atol=0.08)


def test_shapes():
    X, Y = make_data()
    m = MultiOutputRidge().fit(X, Y)
    assert m.coef_.shape == (3, 4)
    assert m.intercept_.shape == (3,)
    assert m.predict(X[:7]).shape == (7, 3)
    assert m.n_targets_ == 3


def test_score_high():
    X, Y = make_data()
    m = MultiOutputRidge(alpha=1.0).fit(X[:300], Y[:300])
    assert m.score(X[300:], Y[300:]) > 0.9


def test_score_per_target_matches_mean():
    X, Y = make_data()
    m = MultiOutputRidge().fit(X, Y)
    per = m.score_per_target(X, Y)
    assert per.shape == (3,)
    assert m.score(X, Y) == pytest.approx(float(per.mean()))


def test_matches_separate_ridge_fits():
    X, Y = make_data()
    m = MultiOutputRidge(alpha=2.0).fit(X, Y)
    for t in range(3):
        Xc, yc = X - X.mean(0), Y[:, t] - Y[:, t].mean()
        coef = np.linalg.solve(Xc.T @ Xc + 2.0 * np.eye(4), Xc.T @ yc)
        assert np.allclose(m.coef_[t], coef)


def test_alpha_shrinks_coefs():
    X, Y = make_data()
    small = MultiOutputRidge(alpha=0.01).fit(X, Y)
    big = MultiOutputRidge(alpha=1000.0).fit(X, Y)
    assert np.linalg.norm(big.coef_) < np.linalg.norm(small.coef_)


def test_intercept_not_penalised():
    X, Y = make_data()
    Y = Y + 100.0
    m = MultiOutputRidge(alpha=1e6).fit(X, Y)
    assert np.allclose(m.predict(X).mean(axis=0), Y.mean(axis=0), atol=1.0)


def test_single_target_1d():
    X, Y = make_data()
    m = MultiOutputRidge().fit(X, Y[:, 0])
    assert m.predict(X[:3]).shape == (3, 1)
    assert m.score(X, Y[:, 0]) > 0.9


def test_exact_fit_noiseless_alpha0():
    X, Y = make_data(noise=0.0)
    m = MultiOutputRidge(alpha=0.0).fit(X, Y)
    assert np.allclose(m.predict(X), Y, atol=1e-8)
    assert m.score(X, Y) == pytest.approx(1.0)


def test_alpha_validation():
    with pytest.raises(ValueError, match="alpha"):
        MultiOutputRidge(alpha=-1)


def test_shape_validation():
    X, Y = make_data()
    with pytest.raises(ValueError):
        MultiOutputRidge().fit(X.ravel(), Y)
    with pytest.raises(ValueError):
        MultiOutputRidge().fit(X, Y[:-1])


def test_nonfinite_rejected():
    X, Y = make_data()
    Y[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        MultiOutputRidge().fit(X, Y)


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        MultiOutputRidge().predict(np.ones((2, 4)))
    X, Y = make_data()
    m = MultiOutputRidge().fit(X, Y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 3)))


def test_score_wrong_targets_and_constant():
    X, Y = make_data()
    m = MultiOutputRidge().fit(X, Y)
    with pytest.raises(ValueError, match="targets"):
        m.score(X, Y[:, :2])
    Yc = Y.copy(); Yc[:, 1] = 5.0
    with pytest.raises(ValueError, match="constant"):
        m.score(X, Yc)
