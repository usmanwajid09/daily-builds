import numpy as np
import pytest
from sgd_regressor.sgd_regressor import SGDRegressor

TRUE = np.array([2.0, -1.0, 0.5, 3.0])


def make_data(seed=0, n=300, noise=0.3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = X @ TRUE + 4.0 + rng.normal(scale=noise, size=n)
    return X, y


def test_recovers_coefs_and_r2():
    X, y = make_data()
    m = SGDRegressor(eta0=0.05, max_iter=200).fit(X, y)
    assert m.score(X, y) > 0.98
    assert np.allclose(m.coef_, TRUE, atol=0.15)
    assert m.intercept_ == pytest.approx(4.0, abs=0.15)


def test_loss_decreases():
    X, y = make_data()
    m = SGDRegressor(eta0=0.05, max_iter=100).fit(X, y)
    assert len(m.loss_history_) == 100
    assert m.loss_history_[-1] < m.loss_history_[0]


@pytest.mark.parametrize("schedule", ["constant", "invscaling", "optimal"])
def test_all_schedules_converge(schedule):
    X, y = make_data()
    m = SGDRegressor(eta0=0.02, learning_rate=schedule,
                     alpha=1e-3, max_iter=300).fit(X, y)
    assert m.score(X, y) > 0.95


def test_eta_schedule_values():
    m = SGDRegressor(eta0=0.1, learning_rate="constant")
    assert m._eta(0) == m._eta(1000) == 0.1
    m = SGDRegressor(eta0=0.1, learning_rate="invscaling", decay=0.01)
    assert m._eta(0) == pytest.approx(0.1)
    assert m._eta(1000) < m._eta(10) < m._eta(0)


def test_huber_robust_to_outliers():
    X, y = make_data()
    y_out = y.copy(); y_out[:15] += 30.0
    hub = SGDRegressor(loss="huber", eta0=0.05, max_iter=300).fit(X, y_out)
    sq = SGDRegressor(loss="squared", eta0=0.05, max_iter=300).fit(X, y_out)
    assert np.linalg.norm(hub.coef_ - TRUE) < np.linalg.norm(sq.coef_ - TRUE)


def test_strong_alpha_shrinks_coefs():
    X, y = make_data()
    small = SGDRegressor(alpha=1e-6, eta0=0.05, max_iter=200).fit(X, y)
    big = SGDRegressor(alpha=0.5, eta0=0.05, max_iter=200).fit(X, y)
    assert np.linalg.norm(big.coef_) < np.linalg.norm(small.coef_)


def test_early_stopping_halts():
    X, y = make_data()
    m = SGDRegressor(eta0=0.05, max_iter=500, early_stopping=True,
                     tol=1e-4, n_iter_no_change=5).fit(X, y)
    assert m.n_iter_ < 500
    assert m.score(X, y) > 0.95


def test_unscaled_features():
    X, y = make_data()
    X2 = X * np.array([1.0, 1000.0, 0.01, 10.0])
    m = SGDRegressor(eta0=0.05, max_iter=200).fit(X2, y)
    assert m.score(X2, y) > 0.98


def test_predict_shape():
    X, y = make_data()
    pred = SGDRegressor(max_iter=20).fit(X, y).predict(X[:6])
    assert pred.shape == (6,) and np.all(np.isfinite(pred))


def test_deterministic_with_seed():
    X, y = make_data()
    a = SGDRegressor(max_iter=50, random_state=7).fit(X, y)
    b = SGDRegressor(max_iter=50, random_state=7).fit(X, y)
    assert np.allclose(a.coef_, b.coef_)


def test_invalid_hyperparams():
    for kwargs in ({"loss": "absolute"}, {"learning_rate": "magic"},
                   {"eta0": 0}, {"alpha": -1}, {"max_iter": 0},
                   {"huber_delta": 0}, {"decay": -1}):
        with pytest.raises(ValueError):
            SGDRegressor(**kwargs)


def test_invalid_inputs():
    X, y = make_data()
    with pytest.raises(ValueError):
        SGDRegressor().fit(X.ravel(), y)
    with pytest.raises(ValueError):
        SGDRegressor().fit(X, y[:-1])
    with pytest.raises(ValueError):
        SGDRegressor().fit(np.full_like(X, np.nan), y)


def test_predict_before_fit_and_wrong_features():
    X, y = make_data()
    with pytest.raises(ValueError):
        SGDRegressor().predict(X)
    m = SGDRegressor(max_iter=5).fit(X, y)
    with pytest.raises(ValueError):
        m.predict(np.zeros((3, 9)))
