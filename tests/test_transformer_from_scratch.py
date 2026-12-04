"""Tests for transformer_from_scratch."""

import numpy as np
import pytest

from transformer_from_scratch.model import (
    TransformerClassifier,
    make_classification_data,
    positional_encoding,
    scaled_dot_product_attention,
    softmax,
)


def test_softmax_rows_sum_to_one():
    x = np.array([[1.0, 2.0, 3.0], [-5.0, 0.0, 5.0]])
    p = softmax(x, axis=1)
    assert p.shape == x.shape
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p > 0)


def test_positional_encoding_shape_and_values():
    pe = positional_encoding(10, 8)
    assert pe.shape == (10, 8)
    # position 0: sin(0)=0 on even dims, cos(0)=1 on odd dims
    assert np.allclose(pe[0, 0::2], 0.0)
    assert np.allclose(pe[0, 1::2], 1.0)
    # different positions differ; rows have unit-ish scale
    assert not np.allclose(pe[0], pe[1])
    with pytest.raises(ValueError):
        positional_encoding(0, 8)
    with pytest.raises(ValueError):
        positional_encoding(4, 7)  # odd d_model


def test_attention_weights_sum_to_one():
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(2, 3, 4))
    K = rng.normal(size=(2, 3, 4))
    V = rng.normal(size=(2, 3, 4))
    out, w = scaled_dot_product_attention(Q, K, V)
    assert out.shape == (2, 3, 4)
    assert np.allclose(w.sum(axis=-1), 1.0)
    assert np.all(w >= 0)
    with pytest.raises(ValueError):
        scaled_dot_product_attention(Q, K, rng.normal(size=(2, 3, 5)))


def test_forward_shapes_and_finite():
    net = TransformerClassifier(input_dim=4, d_model=8, n_heads=2,
                                d_ff=16, n_layers=2, n_classes=3, seq_len=6)
    X = np.random.default_rng(0).normal(size=(5, 6, 4))
    logits, _ = net.forward(X)
    assert logits.shape == (5, 3)
    assert np.all(np.isfinite(logits))
    assert net.predict(X).shape == (5,)


def test_forward_rejects_bad_shapes():
    net = TransformerClassifier(input_dim=4, seq_len=6)
    with pytest.raises(ValueError):
        net.forward(np.zeros((2, 5, 4)))  # wrong seq_len
    with pytest.raises(ValueError):
        net.forward(np.zeros((2, 6, 3)))  # wrong input_dim
    with pytest.raises(ValueError):
        net.forward(np.full((2, 6, 4), np.nan))


def test_invalid_hyperparameters():
    with pytest.raises(ValueError):
        TransformerClassifier(input_dim=4, d_model=7, n_heads=2)
    with pytest.raises(ValueError):
        TransformerClassifier(input_dim=4, d_model=8, n_heads=3)
    with pytest.raises(ValueError):
        TransformerClassifier(input_dim=4, n_classes=0)


def _numeric_grad(net, X, y, key, eps=1e-5):
    orig = net.params[key].copy()
    num = np.zeros_like(orig)
    it = np.nditer(orig, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        net.params[key][idx] = orig[idx] + eps
        lp, _ = net.loss_and_grads(X, y)
        net.params[key][idx] = orig[idx] - eps
        lm, _ = net.loss_and_grads(X, y)
        net.params[key][idx] = orig[idx]
        num[idx] = (lp - lm) / (2 * eps)
        it.iternext()
    return num


def test_gradients_match_numerical():
    net = TransformerClassifier(input_dim=2, d_model=4, n_heads=2,
                                d_ff=6, n_layers=1, n_classes=2,
                                seq_len=3, seed=1)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(3, 3, 2))
    y = np.array([0, 1, 0])
    _, grads = net.loss_and_grads(X, y)
    for key in ("We", "Wh", "L0_Wq", "L0_Wo", "L0_W1", "L0_W2",
                "L0_g1", "L0_b_ln2"):
        num = _numeric_grad(net, X, y, key)
        assert np.allclose(grads[key], num, atol=1e-5), key


def test_loss_decreases_and_learns():
    X_train, y_train = make_classification_data(n=200, seed=0)
    X_test, y_test = make_classification_data(n=64, seed=7)
    net = TransformerClassifier(input_dim=4, d_model=16, n_heads=2,
                                d_ff=32, n_layers=2, n_classes=2,
                                seq_len=8, seed=0)
    losses = net.fit(X_train, y_train, epochs=40, batch_size=32, lr=0.01)
    assert losses[-1] < losses[0]
    assert net.accuracy(X_test, y_test) > 0.9


def test_data_generator_balanced_and_shaped():
    X, y = make_classification_data(n=100, seed=3)
    assert X.shape == (100, 8, 4)
    assert y.shape == (100,)
    assert set(np.unique(y)) <= {0, 1}
    # bump positions differ by class
    assert np.mean(X[y == 0, 2, 0]) > np.mean(X[y == 0, 5, 0])
    assert np.mean(X[y == 1, 5, 0]) > np.mean(X[y == 1, 2, 0])
    with pytest.raises(ValueError):
        make_classification_data(n=10, seq_len=3)
