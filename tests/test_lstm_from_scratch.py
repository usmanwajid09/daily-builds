"""Tests for lstm_from_scratch."""

import numpy as np
import pytest

from lstm_from_scratch.model import (
    LSTM,
    make_sine_dataset,
    mean_mse,
    persistence_mse,
)


def test_forward_shapes():
    net = LSTM(input_size=1, hidden_size=8, output_size=1, seed=0)
    X = np.random.default_rng(0).normal(size=(5, 10, 1))
    y_pred, caches = net.forward(X)
    assert y_pred.shape == (5, 1)
    assert len(caches) == 10
    assert np.all(np.isfinite(y_pred))


def test_bptt_gradients_match_numerical():
    net = LSTM(input_size=1, hidden_size=3, output_size=1, seed=0)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(4, 3, 1))
    y = rng.normal(size=(4, 1))
    _, grads = net.loss_and_grads(X, y)
    eps = 1e-5
    for key in ("Wf", "Wi", "Wg", "Wo", "bf", "bi", "bg", "bo", "Wy", "by"):
        param = net.params[key]
        flat = param.ravel()
        for j in (0, param.size // 2, param.size - 1):
            orig = flat[j]
            flat[j] = orig + eps
            loss_plus, _ = net.loss_and_grads(X, y)
            flat[j] = orig - eps
            loss_minus, _ = net.loss_and_grads(X, y)
            flat[j] = orig
            numerical = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[key].ravel()[j]
            assert abs(numerical - analytic) <= 1e-4 * max(1.0, abs(numerical))


def test_training_reduces_loss_and_beats_baselines():
    X_train, y_train = make_sine_dataset(n=256, seq_len=10, seed=0)
    X_test, y_test = make_sine_dataset(n=64, seq_len=10, seed=99)
    net = LSTM(input_size=1, hidden_size=32, output_size=1, seed=0)
    losses = net.fit(X_train, y_train, epochs=60, batch_size=64, lr=0.01)
    assert losses[-1] < losses[0] * 0.1
    assert net.mse(X_test, y_test) < 0.005
    assert net.mse(X_test, y_test) < persistence_mse(X_test, y_test) / 10
    assert net.mse(X_test, y_test) < mean_mse(y_test) / 100


def test_make_sine_dataset_shapes_and_values():
    X, y = make_sine_dataset(n=20, seq_len=10, step=0.3, seed=1)
    assert X.shape == (20, 10, 1)
    assert y.shape == (20, 1)
    assert np.all(np.abs(X) <= 1.0) and np.all(np.abs(y) <= 1.0)
    # Consecutive sine values one step apart differ by at most the step size.
    diffs = np.abs(np.diff(X[:, :, 0], axis=1))
    assert np.all(diffs <= 0.3 + 1e-9)
    with pytest.raises(ValueError):
        make_sine_dataset(n=0)
    with pytest.raises(ValueError):
        make_sine_dataset(seq_len=0)
    with pytest.raises(ValueError):
        make_sine_dataset(step=0)


def test_baselines_are_worse_than_chance_level():
    X, y = make_sine_dataset(n=100, seq_len=10, seed=5)
    assert persistence_mse(X, y) > 0.01  # repeating last value is a real error
    assert mean_mse(y) > 0.1  # sine values vary around 0


def test_input_validation():
    with pytest.raises(ValueError):
        LSTM(hidden_size=0)
    with pytest.raises(ValueError):
        LSTM(input_size=-1)
    net = LSTM(input_size=1, hidden_size=4, seed=0)
    with pytest.raises(ValueError):
        net.forward(np.zeros((2, 5, 2)))  # wrong input size
    with pytest.raises(ValueError):
        net.forward(np.zeros((2, 0, 1)))  # empty sequence
    with pytest.raises(ValueError):
        net.loss_and_grads(np.zeros((2, 5, 1)), np.zeros((3, 1)))  # batch mismatch
    with pytest.raises(ValueError):
        net.fit(np.zeros((4, 5, 1)), np.zeros((4, 1)), epochs=0)
    with pytest.raises(ValueError):
        net.fit(np.zeros((4, 5, 1)), np.zeros((4, 1)), lr=0)
