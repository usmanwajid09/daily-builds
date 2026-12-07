"""Tests for kernel_kmeans.kernel_kmeans.KernelKMeans."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from kernel_kmeans import KernelKMeans


def _rings(seed=0, n_inner=120, n_outer=200):
    rng = np.random.default_rng(seed)
    inner = rng.normal(0, 0.35, (n_inner, 2))
    ang = rng.uniform(0, 2 * np.pi, n_outer)
    rad = 3.0 + rng.normal(0, 0.15, n_outer)
    outer = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    X = np.vstack([inner, outer])
    y = np.array([0] * n_inner + [1] * n_outer)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def _purity(labels, y, k=2):
    return sum(np.bincount(y[labels == c], minlength=k).max()
               for c in range(k) if np.any(labels == c)) / len(y)


def _blobs(seed=0, n=100):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 0.5, (n, 2)),
                   rng.normal([6, 6], 0.5, (n, 2))])
    return X, np.array([0] * n + [1] * n)


def test_rbf_separates_rings():
    X, y = _rings()
    km = KernelKMeans(2, kernel="rbf", gamma=0.5, n_init=4,
                      random_state=0).fit(X)
    assert _purity(km.labels_, y) > 0.95


def test_linear_kernel_fails_on_rings():
    X, y = _rings()
    km = KernelKMeans(2, kernel="linear", n_init=4, random_state=0).fit(X)
    assert _purity(km.labels_, y) < 0.85


def test_linear_kernel_matches_plain_kmeans_on_blobs():
    X, y = _blobs()
    km = KernelKMeans(2, kernel="linear", n_init=4, random_state=0).fit(X)
    assert _purity(km.labels_, y) > 0.98
    # Linear-kernel inertia is ordinary Euclidean inertia.
    centers = np.vstack([X[km.labels_ == c].mean(axis=0) for c in range(2)])
    manual = np.sum((X - centers[km.labels_]) ** 2)
    assert km.inertia_ == pytest.approx(manual, rel=1e-6)


def test_precomputed_kernel():
    X, y = _rings()
    sq = (np.sum(X ** 2, axis=1)[:, None] - 2 * X @ X.T
          + np.sum(X ** 2, axis=1)[None, :])
    K = np.exp(-0.5 * np.maximum(sq, 0.0))
    km = KernelKMeans(2, kernel="precomputed", n_init=4, random_state=0)
    labels = km.fit_predict(K)
    assert _purity(labels, y) > 0.95
    with pytest.raises(ValueError, match="precomputed"):
        km.predict(X[:3])


def test_polynomial_kernel_on_blobs():
    X, y = _blobs()
    km = KernelKMeans(2, kernel="polynomial", degree=2, n_init=4,
                      random_state=0).fit(X)
    assert _purity(km.labels_, y) > 0.95


def test_predict_new_points():
    X, y = _rings()
    km = KernelKMeans(2, kernel="rbf", gamma=0.5, n_init=4,
                      random_state=0).fit(X)
    # Training points predict to their own labels.
    assert np.array_equal(km.predict(X), km.labels_)
    centre_cluster = km.labels_[np.argmin(np.linalg.norm(X, axis=1))]
    assert km.predict(np.array([[0.0, 0.0]]))[0] == centre_cluster


def test_deterministic_and_sizes():
    X, _ = _blobs()
    a = KernelKMeans(2, random_state=3).fit(X)
    b = KernelKMeans(2, random_state=3).fit(X)
    assert np.array_equal(a.labels_, b.labels_)
    assert a.cluster_sizes_.sum() == len(X)
    assert np.all(a.cluster_sizes_ > 0)
    assert a.inertia_ >= 0


def test_more_clusters():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.4, (60, 2))
                   for c in ([0, 0], [6, 0], [0, 6])])
    y = np.repeat(np.arange(3), 60)
    km = KernelKMeans(3, kernel="rbf", gamma=0.5, n_init=4,
                      random_state=0).fit(X)
    assert _purity(km.labels_, y, k=3) > 0.98


def test_invalid_params_raise():
    with pytest.raises(ValueError, match="n_clusters"):
        KernelKMeans(0)
    with pytest.raises(ValueError, match="kernel"):
        KernelKMeans(2, kernel="sigmoid")
    with pytest.raises(ValueError, match="gamma"):
        KernelKMeans(2, gamma=-1)


def test_invalid_data_raises():
    X, _ = _blobs()
    with pytest.raises(ValueError, match="exceeds n_samples"):
        KernelKMeans(10_000).fit(X)
    with pytest.raises(ValueError, match="2D"):
        KernelKMeans(2).fit(X[:, 0])
    bad = X.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        KernelKMeans(2).fit(bad)


def test_invalid_precomputed_raises():
    with pytest.raises(ValueError, match="square"):
        KernelKMeans(2, kernel="precomputed").fit(np.ones((3, 4)))
    K = np.eye(4); K[0, 1] = 0.5  # asymmetric
    with pytest.raises(ValueError, match="symmetric"):
        KernelKMeans(2, kernel="precomputed").fit(K)


def test_predict_before_fit_and_shape_mismatch():
    with pytest.raises(RuntimeError, match="not fitted"):
        KernelKMeans(2).predict(np.zeros((2, 2)))
    X, _ = _blobs()
    km = KernelKMeans(2, random_state=0).fit(X)
    with pytest.raises(ValueError, match="features"):
        km.predict(np.zeros((2, 3)))
