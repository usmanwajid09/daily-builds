"""Tests for lle_embedding."""

import numpy as np
import pytest

from lle_embedding.model import (
    k_nearest_neighbours,
    lle,
    make_s_curve,
    make_swiss_roll,
    neighbour_preservation,
    reconstruction_weights,
)


def test_generators():
    X = make_swiss_roll(n=100, seed=0)
    assert X.shape == (100, 3)
    assert np.all(np.isfinite(X))
    X = make_s_curve(n=100, seed=0)
    assert X.shape == (100, 3)
    with pytest.raises(ValueError):
        make_swiss_roll(n=0)
    with pytest.raises(ValueError):
        make_s_curve(n=10, noise=-1.0)


def test_knn_excludes_self_and_is_sorted():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    idx = k_nearest_neighbours(X, k=5)
    assert idx.shape == (20, 5)
    for i in range(20):
        assert i not in idx[i]
        d = np.linalg.norm(X[idx[i]] - X[i], axis=1)
        assert np.all(np.diff(d) >= 0)  # sorted by distance
    with pytest.raises(ValueError):
        k_nearest_neighbours(X, k=20)
    with pytest.raises(ValueError):
        k_nearest_neighbours(X, k=0)
    with pytest.raises(ValueError):
        k_nearest_neighbours(np.zeros((5, 3, 2)), k=2)


def test_reconstruction_weights_sum_to_one():
    X = make_s_curve(n=60, seed=1)
    idx = k_nearest_neighbours(X, k=8)
    W = reconstruction_weights(X, idx)
    assert W.shape == (60, 60)
    assert np.allclose(W.sum(axis=1), 1.0)
    # only neighbours have non-zero weights
    for i in range(60):
        nz = np.flatnonzero(np.abs(W[i]) > 1e-12)
        assert set(nz.tolist()) <= set(idx[i].tolist())
    # reconstruction is accurate on a locally-flat manifold
    rel = np.linalg.norm(X - W @ X) / np.linalg.norm(X)
    assert rel < 0.05


def test_lle_shapes_and_eigenvalues():
    X = make_s_curve(n=80, seed=2)
    Y, eigvals = lle(X, n_components=2, k=10)
    assert Y.shape == (80, 2)
    assert np.all(np.isfinite(Y))
    assert eigvals.shape == (3,)
    assert np.all(np.diff(eigvals) >= -1e-12)  # ascending
    assert eigvals[0] < 1e-8  # ~0: constant eigenvector
    assert np.allclose(np.linalg.norm(Y, axis=0), 1.0)  # unit columns
    with pytest.raises(ValueError):
        lle(X, n_components=3, k=10)  # == ambient dim
    with pytest.raises(ValueError):
        lle(X, n_components=0, k=10)


def test_lle_preserves_local_structure():
    X = make_s_curve(n=200, seed=3)
    Y, _ = lle(X, n_components=2, k=12)
    preserved = neighbour_preservation(X, Y, k=10)
    # strict 10-of-10 overlap metric: LLE keeps ~0.6 of each point's
    # neighbours (chance level is 10/199 ~= 0.05); the unrolling is
    # nonlinear, so exact neighbourhoods shuffle within the local patch.
    assert preserved > 0.4


def test_neighbour_preservation_basics():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    # identical embedding preserves everything
    assert neighbour_preservation(X, X, k=5) == pytest.approx(1.0)
    # random embedding preserves little
    Y = rng.normal(size=(50, 2))
    assert neighbour_preservation(X, Y, k=5) < 0.5
    with pytest.raises(ValueError):
        neighbour_preservation(X, X[:10], k=5)
    with pytest.raises(ValueError):
        neighbour_preservation(X, X, k=50)
