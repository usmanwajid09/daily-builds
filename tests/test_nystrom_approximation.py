"""Tests for the Nyström RBF kernel approximation."""

import numpy as np
import pytest

from nystrom_approximation.nystrom_approximation import (
    NystromApproximation,
    rbf_kernel,
)


def _blobs(seed=0, n_per=60):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
    return np.vstack([c + rng.normal(scale=0.5, size=(n_per, 2))
                      for c in centers])


def test_transform_shape():
    X = _blobs()
    model = NystromApproximation(n_components=30, random_state=0).fit(X)
    Z = model.transform(X)
    assert Z.shape[0] == X.shape[0]
    assert 0 < Z.shape[1] <= 30


def test_all_points_as_landmarks_recovers_exact_kernel():
    X = _blobs(n_per=15)
    model = NystromApproximation(
        n_components=len(X), gamma=0.3, random_state=0).fit(X)
    assert model.reconstruction_error(X) < 1e-6
    np.testing.assert_allclose(
        model.approximate_kernel(X), rbf_kernel(X, X, 0.3), atol=1e-6)


def test_more_landmarks_lower_error():
    X = _blobs()
    few = NystromApproximation(n_components=10, random_state=0).fit(X)
    many = NystromApproximation(n_components=90, random_state=0).fit(X)
    assert many.reconstruction_error(X) < few.reconstruction_error(X)
    assert many.reconstruction_error(X) < 0.05


def test_approximate_kernel_symmetric_psd_and_diag_near_one():
    X = _blobs()
    model = NystromApproximation(n_components=60, random_state=1).fit(X)
    K = model.approximate_kernel(X)
    np.testing.assert_allclose(K, K.T, atol=1e-10)
    assert np.min(np.linalg.eigvalsh(K)) > -1e-8
    assert np.all(np.abs(np.diag(K) - 1.0) < 0.1)


def test_approximate_kernel_cross_shape():
    X = _blobs()
    model = NystromApproximation(n_components=20, random_state=0).fit(X)
    assert model.approximate_kernel(X[:10], X[:7]).shape == (10, 7)


def test_landmarks_are_rows_of_training_data():
    X = _blobs()
    model = NystromApproximation(n_components=25, random_state=3).fit(X)
    np.testing.assert_allclose(model.components_, X[model.landmark_indices_])
    assert len(np.unique(model.landmark_indices_)) == 25


def test_default_gamma_is_one_over_n_features():
    X = _blobs()
    model = NystromApproximation(n_components=10, random_state=0).fit(X)
    assert model.gamma_ == pytest.approx(0.5)


def test_deterministic_with_seed_and_fit_transform():
    X = _blobs()
    a = NystromApproximation(n_components=20, random_state=7).fit_transform(X)
    b = NystromApproximation(n_components=20, random_state=7).fit_transform(X)
    np.testing.assert_allclose(a, b)


def test_rbf_kernel_known_values():
    X = np.array([[0.0], [1.0]])
    K = rbf_kernel(X, X, gamma=0.5)
    assert K[0, 0] == pytest.approx(1.0)
    assert K[0, 1] == pytest.approx(np.exp(-0.5))


def test_invalid_n_components():
    with pytest.raises(ValueError):
        NystromApproximation(n_components=0)
    with pytest.raises(ValueError):
        NystromApproximation(n_components=2.5)


def test_invalid_gamma():
    with pytest.raises(ValueError):
        NystromApproximation(gamma=0.0)
    with pytest.raises(ValueError):
        NystromApproximation(gamma=-1.0)


def test_more_components_than_samples_raises():
    with pytest.raises(ValueError):
        NystromApproximation(n_components=1000).fit(_blobs(n_per=10))


def test_bad_fit_input_raises():
    model = NystromApproximation(n_components=5)
    with pytest.raises(ValueError):
        model.fit(np.zeros(10))                      # 1-D
    with pytest.raises(ValueError):
        model.fit(np.array([[1.0, np.nan]] * 10))    # non-finite
    with pytest.raises(ValueError):
        model.fit(np.empty((0, 2)))                  # empty


def test_transform_before_fit_and_wrong_features_raise():
    X = _blobs()
    with pytest.raises(ValueError):
        NystromApproximation(n_components=5).transform(X)
    model = NystromApproximation(n_components=5, random_state=0).fit(X)
    with pytest.raises(ValueError):
        model.transform(np.zeros((4, 3)))
