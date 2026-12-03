"""Tests for xgboost_from_scratch."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xgboost_from_scratch.model import (
    XGBoostRegressor, DecisionStumpRegressor, r2_score,
    mean_squared_error, collect_leaf_weights)
from xgboost_from_scratch.demo import make_data


def _data(n=400, seed=0):
    return make_data(n=n, seed=seed)


def _split(X, y, n_test=100, seed=1):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    return X[perm[n_test:]], y[perm[n_test:]], X[perm[:n_test]], y[perm[:n_test]]


def test_fit_predict_shapes():
    X, y = _data()
    X_train, y_train, X_test, _ = _split(X, y)
    model = XGBoostRegressor(n_estimators=20, random_state=0)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    assert preds.shape == (len(X_test),)
    assert np.isfinite(preds).all()
    # A single row still returns a length-1 array.
    assert model.predict(X_test[:1]).shape == (1,)


def test_r2_beats_stump_baseline():
    X, y = _data(n=800, seed=42)
    X_train, y_train, X_test, y_test = _split(X, y)
    model = XGBoostRegressor(n_estimators=150, learning_rate=0.1,
                             max_depth=3, early_stopping_rounds=20,
                             random_state=42)
    model.fit(X_train, y_train)
    stump = DecisionStumpRegressor().fit(X_train, y_train)
    model_r2 = r2_score(y_test, model.predict(X_test))
    stump_r2 = r2_score(y_test, stump.predict(X_test))
    assert model_r2 > 0.8
    assert model_r2 > stump_r2 + 0.3


def test_early_stopping_uses_fewer_trees_than_max():
    # A simple signal plus heavy noise: validation MSE plateaus fast.
    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, size=(400, 3))
    y = 5 * X[:, 0] + rng.normal(0, 2.0, size=400)
    model = XGBoostRegressor(n_estimators=200, learning_rate=0.3,
                             max_depth=2, early_stopping_rounds=5,
                             random_state=3)
    model.fit(X, y)
    assert model.n_trees_used_ < 200
    assert model.best_iteration_ < model.n_trees_used_
    assert model.best_val_mse_ == min(model.val_mse_history_)


def test_no_early_stopping_uses_all_trees():
    X, y = _data()
    model = XGBoostRegressor(n_estimators=10, random_state=0)
    model.fit(X, y)
    assert model.n_trees_used_ == 10


def test_lambda_shrinks_leaf_weights():
    X, y = _data(n=200, seed=5)
    small = XGBoostRegressor(n_estimators=1, max_depth=1, reg_lambda=0.0,
                             learning_rate=1.0, random_state=0)
    big = XGBoostRegressor(n_estimators=1, max_depth=1, reg_lambda=100.0,
                           learning_rate=1.0, random_state=0)
    small.fit(X, y)
    big.fit(X, y)
    w_small = np.abs(small.leaf_weights())
    w_big = np.abs(big.leaf_weights())
    assert w_small.max() > w_big.max()
    assert w_big.mean() < w_small.mean()


def test_input_validation_errors():
    X, y = _data(n=50)
    with pytest.raises(ValueError, match="must be a 2D array"):
        XGBoostRegressor().fit(X[0], y)
    with pytest.raises(ValueError, match="must be a 1D array"):
        XGBoostRegressor().fit(X, y.reshape(-1, 1))
    with pytest.raises(ValueError, match="same number of rows"):
        XGBoostRegressor().fit(X, y[:-1])
    with pytest.raises(ValueError, match="must not be empty"):
        XGBoostRegressor().fit(X[:0], y[:0])
    with pytest.raises(ValueError, match="finite"):
        XGBoostRegressor().fit(np.vstack([X, [np.nan] * X.shape[1]]),
                               np.append(y, 0.0))
    with pytest.raises(ValueError, match="n_estimators"):
        XGBoostRegressor(n_estimators=0)
    with pytest.raises(ValueError, match="learning_rate"):
        XGBoostRegressor(learning_rate=0.0)
    with pytest.raises(ValueError, match="learning_rate"):
        XGBoostRegressor(learning_rate=1.5)
    with pytest.raises(ValueError, match="max_depth"):
        XGBoostRegressor(max_depth=0)
    with pytest.raises(ValueError, match="reg_lambda"):
        XGBoostRegressor(reg_lambda=-1.0)
    with pytest.raises(ValueError, match="n_bins"):
        XGBoostRegressor(n_bins=1)
    with pytest.raises(ValueError, match="early_stopping_rounds"):
        XGBoostRegressor(early_stopping_rounds=0)
    with pytest.raises(ValueError, match="validation_fraction"):
        XGBoostRegressor(validation_fraction=1.0)


def test_unfitted_predict_raises():
    model = XGBoostRegressor()
    X, _ = _data(n=10)
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(X)
    with pytest.raises(ValueError, match="not fitted"):
        model.leaf_weights()
    stump = DecisionStumpRegressor()
    with pytest.raises(ValueError, match="not fitted"):
        stump.predict(X)


def test_predict_wrong_feature_count_raises():
    X, y = _data(n=50)
    model = XGBoostRegressor(n_estimators=5, random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, X.shape[1] + 1)))


def test_r2_score_basics():
    assert r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(1.0)
    assert r2_score([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]) == pytest.approx(0.0)
    assert r2_score([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) < 0.0
    with pytest.raises(ValueError, match="same shape"):
        r2_score([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="must not be empty"):
        r2_score([], [])


def test_reproducible_with_same_seed():
    X, y = _data()
    a = XGBoostRegressor(n_estimators=15, random_state=7).fit(X, y)
    b = XGBoostRegressor(n_estimators=15, random_state=7).fit(X, y)
    assert np.allclose(a.predict(X), b.predict(X))


def test_stump_fits_constant_feature_data():
    X = np.ones((20, 2))
    y = np.arange(20, dtype=float)
    stump = DecisionStumpRegressor().fit(X, y)
    assert np.allclose(stump.predict(X), y.mean())
    model = XGBoostRegressor(n_estimators=5, random_state=0).fit(X, y)
    assert np.allclose(model.predict(X), y.mean(), atol=1e-6)


def test_collect_leaf_weights_counts_leaves():
    X, y = _data(n=100, seed=9)
    model = XGBoostRegressor(n_estimators=3, max_depth=2,
                             random_state=0).fit(X, y)
    weights = collect_leaf_weights(model.trees_[0])
    assert 1 <= len(weights) <= 4  # depth-2 tree has at most 4 leaves
    assert all(np.isfinite(w) for w in weights)
    assert len(model.leaf_weights()) >= len(weights)


def test_mse_decreases_with_more_trees():
    X, y = _data()
    model = XGBoostRegressor(n_estimators=30, learning_rate=0.1,
                             random_state=0).fit(X, y)
    hist = model.train_mse_history_
    assert len(hist) == 30
    assert hist[-1] < hist[0]
