"""Tests for gru_from_scratch."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gru_from_scratch.model import (GRUCell, GRURegressor, make_sine_data,
                                    persistence_mse, mean_squared_error,
                                    sigmoid)


def _small_data(n=60, seq_len=10, seed=0):
    return make_sine_data(n, seq_len, seed=seed)


# -- forward shapes ----------------------------------------------------

def test_forward_shapes():
    rng = np.random.default_rng(0)
    cell = GRUCell(input_size=1, hidden_size=8, rng=rng)
    x_t = rng.normal(size=(5, 1))
    h_prev = np.zeros((5, 8))
    h, cache = cell.forward_step(x_t, h_prev)
    assert h.shape == (5, 8)
    assert np.isfinite(h).all()
    assert np.abs(h).max() <= 1.0  # GRU hidden state is a convex mix of tanh

    X, y = _small_data()
    model = GRURegressor(hidden_size=8, epochs=5, seed=1)
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == (len(X),)
    assert np.isfinite(preds).all()
    assert len(model.history_) == 5


def test_sigmoid_extremes():
    assert sigmoid(np.array([0.0]))[0] == pytest.approx(0.5)
    assert sigmoid(np.array([100.0]))[0] == pytest.approx(1.0)
    assert sigmoid(np.array([-100.0]))[0] == pytest.approx(0.0)


# -- learning ----------------------------------------------------------

def test_training_reduces_loss():
    X, y = _small_data(n=100, seq_len=12)
    model = GRURegressor(hidden_size=12, epochs=80, learning_rate=0.01,
                         seed=7)
    model.fit(X, y)
    assert model.history_[-1] < model.history_[0]
    assert model.history_[-1] < 0.01


def test_prediction_beats_persistence_baseline():
    X_train, y_train = make_sine_data(200, 20, seed=0)
    X_test, y_test = make_sine_data(60, 20, seed=1)
    model = GRURegressor(hidden_size=16, epochs=150, learning_rate=0.01,
                         seed=42)
    model.fit(X_train, y_train)
    test_mse = mean_squared_error(y_test, model.predict(X_test))
    baseline = persistence_mse(X_test, y_test)
    assert test_mse < baseline / 5.0
    assert test_mse < 0.001


def test_predict_next_single_window():
    X, y = make_sine_data(100, 20, seed=0)
    model = GRURegressor(hidden_size=16, epochs=100, seed=42)
    model.fit(X, y)
    pred = model.predict_next(X[0, :, 0])
    assert isinstance(pred, float)
    assert abs(pred - y[0]) < 0.1


# -- BPTT gradient check -----------------------------------------------

def test_bptt_gradients_match_numerical():
    """Central-difference check of every analytic BPTT gradient."""
    X, y = make_sine_data(2, 3, seed=3)
    model = GRURegressor(input_size=1, hidden_size=3, epochs=1, seed=5)
    model._init_params()
    loss, grads = model._loss_and_grads(X, y)
    eps = 1e-5
    for name, param in model.params.items():
        num = np.zeros_like(param)
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            old = param[idx]
            param[idx] = old + eps
            loss_plus, _ = model._loss_and_grads(X, y)
            param[idx] = old - eps
            loss_minus, _ = model._loss_and_grads(X, y)
            param[idx] = old
            num[idx] = (loss_plus - loss_minus) / (2 * eps)
            it.iternext()
        assert np.allclose(grads[name], num, rtol=1e-4, atol=1e-6), name


# -- validation ----------------------------------------------------------

def test_invalid_hyperparameters():
    with pytest.raises(ValueError, match="hidden_size"):
        GRURegressor(hidden_size=0)
    with pytest.raises(ValueError, match="learning_rate"):
        GRURegressor(learning_rate=0.0)
    with pytest.raises(ValueError, match="learning_rate"):
        GRURegressor(learning_rate=-0.1)
    with pytest.raises(ValueError, match="epochs"):
        GRURegressor(epochs=0)
    with pytest.raises(ValueError, match="input_size"):
        GRUCell(input_size=0, hidden_size=4,
                rng=np.random.default_rng(0))


def test_fit_rejects_bad_data():
    model = GRURegressor()
    X, y = _small_data()
    with pytest.raises(ValueError, match="shape"):
        model.fit(np.zeros((10, 5)), y[:10])          # 2-D, not 3-D
    with pytest.raises(ValueError, match="shape"):
        model.fit(X, y[:5])                           # y length mismatch
    with pytest.raises(ValueError, match="non-empty"):
        model.fit(np.zeros((0, 5, 1)), np.zeros(0))   # empty
    with pytest.raises(ValueError, match="epochs"):
        model.fit(X, y, epochs=0)
    with pytest.raises(ValueError, match="finite"):
        bad = X.copy()
        bad[0, 0, 0] = np.nan
        model.fit(bad, y)


def test_unfitted_predict_raises():
    model = GRURegressor()
    X, _ = _small_data()
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(X)
    with pytest.raises(ValueError, match="not fitted"):
        model.predict_next(X[0, :, 0])


def test_predict_rejects_wrong_seq_len():
    X, y = _small_data(seq_len=10)
    model = GRURegressor(epochs=5, seed=1)
    model.fit(X, y)
    X_wrong, _ = _small_data(seq_len=8)
    with pytest.raises(ValueError, match="seq_len"):
        model.predict(X_wrong)
    with pytest.raises(ValueError, match="1-D"):
        model.predict_next(np.zeros((10, 1)))


def test_make_sine_data_validation():
    with pytest.raises(ValueError, match="n_sequences"):
        make_sine_data(0, 10)
    with pytest.raises(ValueError, match="seq_len"):
        make_sine_data(10, 0)
    X, y = make_sine_data(5, 4)
    assert X.shape == (5, 4, 1)
    assert y.shape == (5,)


def test_persistence_and_mse_validation():
    X, y = _small_data()
    with pytest.raises(ValueError, match="shape"):
        mean_squared_error(y, y[:5])
    with pytest.raises(ValueError, match="non-empty"):
        mean_squared_error(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="shape"):
        persistence_mse(X, y[:5])


# -- determinism ---------------------------------------------------------

def test_determinism_with_fixed_seed():
    X, y = _small_data()
    m1 = GRURegressor(hidden_size=8, epochs=20, seed=123)
    m1.fit(X, y)
    m2 = GRURegressor(hidden_size=8, epochs=20, seed=123)
    m2.fit(X, y)
    assert np.allclose(m1.predict(X), m2.predict(X))
    assert m1.history_ == m2.history_

    m3 = GRURegressor(hidden_size=8, epochs=20, seed=999)
    m3.fit(X, y)
    assert not np.allclose(m1.predict(X), m3.predict(X))
