"""Tests for ard_regression."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ard_regression.model import ARDRegressor

TRUE_COEF = np.array([3.0, 0.0, -2.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 0.0])
NOISE_STD = 0.1


def make_data(n_samples, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, len(TRUE_COEF)))
    y = X @ TRUE_COEF + rng.normal(0, NOISE_STD, size=n_samples)
    return X, y


@pytest.fixture(scope="module")
def fitted():
    X, y = make_data(200, seed=42)
    model = ARDRegressor()
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def data():
    return make_data(200, seed=42)


def test_fit_predict_shapes(fitted, data):
    X, y = data
    assert fitted.coef_.shape == (10,)
    assert fitted.alpha_.shape == (10,)
    assert np.isfinite(fitted.intercept_)
    preds = fitted.predict(X)
    assert preds.shape == (len(y),)
    assert np.isfinite(preds).all()
    # Single-row prediction keeps its shape too.
    assert fitted.predict(X[:1]).shape == (1,)


def test_sparse_recovery(fitted):
    relevant = TRUE_COEF != 0
    irrelevant = ~relevant
    # Relevant coefficients recovered close to the truth.
    assert np.allclose(fitted.coef_[relevant], TRUE_COEF[relevant],
                       atol=0.15)
    # Irrelevant features shrunk to (essentially) zero.
    assert np.abs(fitted.coef_[irrelevant]).max() < 0.05


def test_irrelevant_features_pruned_to_zero():
    X, y = make_data(200, seed=42)
    model = ARDRegressor(prune_threshold=1e3)
    model.fit(X, y)
    irrelevant = TRUE_COEF == 0
    assert (model.coef_[irrelevant] == 0.0).all()
    assert set(model.relevant_features_) == {0, 2, 5}


def test_evidence_increases(fitted):
    history = fitted.log_evidence_history_
    assert len(history) > 1
    assert history[-1] > history[0]
    assert np.isfinite(history).all()
    assert fitted.log_evidence_ == history[-1]


def test_irrelevant_alpha_much_larger_than_relevant(fitted):
    relevant = TRUE_COEF != 0
    irrelevant = ~relevant
    # Pruned features have infinite precision; the rest are still huge.
    min_irrelevant = np.min(fitted.alpha_[irrelevant])
    max_relevant = np.max(fitted.alpha_[relevant])
    assert min_irrelevant > 100 * max_relevant


def test_high_r2_on_held_out_data(fitted):
    X_test, y_test = make_data(100, seed=7)
    assert fitted.score(X_test, y_test) > 0.99


def test_noise_precision_recovers_true_noise(fitted):
    # True beta is 1 / 0.1^2 = 100; allow a generous band.
    assert 50.0 < fitted.beta_ < 200.0


def test_input_validation(data):
    X, y = data
    with pytest.raises(ValueError, match="2-D"):
        ARDRegressor().fit(X[0], y)
    with pytest.raises(ValueError, match="1-D"):
        ARDRegressor().fit(X, y.reshape(-1, 1))
    with pytest.raises(ValueError, match="non-empty"):
        ARDRegressor().fit(np.empty((0, 3)), np.empty(0))
    with pytest.raises(ValueError, match="same number of samples"):
        ARDRegressor().fit(X, y[:-1])
    with pytest.raises(ValueError, match="finite"):
        X_bad = X.copy()
        X_bad[0, 0] = np.inf
        ARDRegressor().fit(X_bad, y)
    # Predict with the wrong number of features.
    model = ARDRegressor().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((5, 3)))


def test_invalid_hyperparameters():
    with pytest.raises(ValueError, match="alpha_init"):
        ARDRegressor(alpha_init=0)
    with pytest.raises(ValueError, match="alpha_init"):
        ARDRegressor(alpha_init=-1)
    with pytest.raises(ValueError, match="beta_init"):
        ARDRegressor(beta_init=0)
    with pytest.raises(ValueError, match="max_iter"):
        ARDRegressor(max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        ARDRegressor(tol=0)
    with pytest.raises(ValueError, match="prune_threshold"):
        ARDRegressor(prune_threshold=-5)


def test_unfitted_predict_raises(data):
    X, _ = data
    model = ARDRegressor()
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(X)
    with pytest.raises(ValueError, match="not fitted"):
        model.score(X, np.zeros(len(X)))
    with pytest.raises(ValueError, match="not fitted"):
        _ = model.relevant_features_


def test_fit_returns_self_and_is_repeatable(data):
    X, y = data
    model = ARDRegressor()
    assert model.fit(X, y) is model
    first = model.coef_.copy()
    model.fit(X, y)
    assert np.allclose(model.coef_, first)


def test_no_intercept_mode():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((150, 4))
    true = np.array([2.0, 0.0, -1.0, 0.0])
    y = X @ true + rng.normal(0, 0.1, size=150)
    model = ARDRegressor(fit_intercept=False)
    model.fit(X, y)
    assert model.intercept_ == 0.0
    assert np.allclose(model.coef_[[0, 2]], true[[0, 2]], atol=0.15)
    assert np.abs(model.coef_[[1, 3]]).max() < 0.05
