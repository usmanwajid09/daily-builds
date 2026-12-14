"""Tests for Random Kitchen Sinks (random Fourier features)."""

import numpy as np
import pytest

from random_kitchen_sinks.random_kitchen_sinks import (
    RandomFourierFeatures,
    RandomKitchenSinks,
    rbf_kernel,
)


def _data(seed=0, n=150, d=4):
    return np.random.default_rng(seed).normal(size=(n, d))


def test_transform_shape():
    X = _data()
    model = RandomKitchenSinks(n_components=64, random_state=0).fit(X)
    assert model.transform(X).shape == (150, 64)
    assert model.random_weights_.shape == (4, 64)
    assert model.random_offset_.shape == (64,)


def test_kernel_approximation_close_with_many_features():
    X = _data()
    model = RandomKitchenSinks(n_components=4000, random_state=0).fit(X)
    assert model.kernel_error(X) < 0.05
    np.testing.assert_allclose(
        model.approximate_kernel(X), rbf_kernel(X, X, model.gamma_), atol=0.1)


def test_more_features_lower_error():
    X = _data()
    small = RandomKitchenSinks(n_components=16, random_state=0).fit(X)
    large = RandomKitchenSinks(n_components=2048, random_state=0).fit(X)
    assert large.kernel_error(X) < small.kernel_error(X)


def test_diagonal_approximates_one():
    X = _data()
    model = RandomKitchenSinks(n_components=2000, random_state=0).fit(X)
    diag = np.diag(model.approximate_kernel(X))
    assert np.mean(np.abs(diag - 1.0)) < 0.05


def test_approximate_kernel_cross_and_symmetric():
    X = _data()
    model = RandomKitchenSinks(n_components=128, random_state=0).fit(X)
    assert model.approximate_kernel(X[:10], X[:7]).shape == (10, 7)
    K = model.approximate_kernel(X)
    np.testing.assert_allclose(K, K.T, atol=1e-12)


def test_default_gamma_and_weight_scale():
    X = _data(d=4)
    model = RandomKitchenSinks(n_components=20000, random_state=0).fit(X)
    assert model.gamma_ == pytest.approx(0.25)
    # Weights are N(0, 2*gamma), so their std is sqrt(0.5).
    assert np.std(model.random_weights_) == pytest.approx(np.sqrt(0.5), abs=0.02)
    assert np.all((model.random_offset_ >= 0)
                  & (model.random_offset_ < 2 * np.pi))


def test_deterministic_with_seed_and_fit_transform():
    X = _data()
    a = RandomKitchenSinks(n_components=32, random_state=7).fit_transform(X)
    b = RandomKitchenSinks(n_components=32, random_state=7).fit_transform(X)
    np.testing.assert_allclose(a, b)
    c = RandomKitchenSinks(n_components=32, random_state=8).fit_transform(X)
    assert not np.allclose(a, c)


def test_alias_is_same_class():
    assert RandomFourierFeatures is RandomKitchenSinks


def test_rbf_kernel_known_values_and_shape_mismatch():
    K = rbf_kernel(np.array([[0.0]]), np.array([[2.0]]), gamma=0.25)
    assert K[0, 0] == pytest.approx(np.exp(-1.0))
    with pytest.raises(ValueError):
        rbf_kernel(np.zeros((2, 3)), np.zeros((2, 2)), gamma=0.5)


def test_invalid_n_components():
    with pytest.raises(ValueError):
        RandomKitchenSinks(n_components=0)
    with pytest.raises(ValueError):
        RandomKitchenSinks(n_components="many")


def test_invalid_gamma():
    with pytest.raises(ValueError):
        RandomKitchenSinks(gamma=0.0)
    with pytest.raises(ValueError):
        RandomKitchenSinks(gamma=np.inf)


def test_bad_fit_input_raises():
    model = RandomKitchenSinks(n_components=8)
    with pytest.raises(ValueError):
        model.fit(np.zeros(10))
    with pytest.raises(ValueError):
        model.fit(np.array([[1.0, np.inf]] * 5))
    with pytest.raises(ValueError):
        model.fit(np.empty((5, 0)))


def test_transform_before_fit_and_wrong_features_raise():
    X = _data()
    with pytest.raises(ValueError):
        RandomKitchenSinks(n_components=8).transform(X)
    model = RandomKitchenSinks(n_components=8, random_state=0).fit(X)
    with pytest.raises(ValueError):
        model.transform(np.zeros((3, 5)))
    with pytest.raises(ValueError):
        model.kernel_error(np.zeros((3, 5)))
