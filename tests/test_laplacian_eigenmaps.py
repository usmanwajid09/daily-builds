"""Tests for laplacian_eigenmaps."""
import numpy as np
import pytest

from laplacian_eigenmaps.laplacian_eigenmaps import LaplacianEigenmaps


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, 0.4, (50, 4)) for c in ([0] * 4, [6] + [0] * 3)])
    return X, np.repeat([0, 1], 50)


def test_embedding_shape():
    X, _ = blobs()
    emb = LaplacianEigenmaps(n_components=2, n_neighbors=6).fit_transform(X)
    assert emb.shape == (100, 2)


def test_clusters_separated_in_embedding():
    X, y = blobs()
    emb = LaplacianEigenmaps(n_components=1, n_neighbors=6).fit_transform(X)
    # First coordinate should take clearly different values per cluster.
    assert abs(emb[y == 0].mean() - emb[y == 1].mean()) > 5 * emb[y == 0].std()


def test_eigenvalues_sorted_and_nontrivial():
    X, _ = blobs()
    model = LaplacianEigenmaps(n_components=3, n_neighbors=6).fit(X)
    assert np.all(np.diff(model.eigenvalues_) >= -1e-10)
    assert np.all(model.eigenvalues_ > -1e-10)
    assert np.all(model.eigenvalues_ <= 2.0 + 1e-10)  # normalised Laplacian bound


def test_embedding_columns_orthonormal():
    X, _ = blobs()
    emb = LaplacianEigenmaps(n_components=3, n_neighbors=6).fit_transform(X)
    assert np.allclose(emb.T @ emb, np.eye(3), atol=1e-8)


def test_affinity_symmetric_zero_diagonal():
    X, _ = blobs()
    model = LaplacianEigenmaps(n_neighbors=5).fit(X)
    assert np.allclose(model.affinity_, model.affinity_.T)
    assert np.allclose(np.diag(model.affinity_), 0.0)
    assert model.affinity_.min() >= 0.0 and model.affinity_.max() <= 1.0


def test_each_point_has_neighbors():
    X, _ = blobs()
    model = LaplacianEigenmaps(n_neighbors=5).fit(X)
    assert np.all((model.affinity_ > 0).sum(axis=1) >= 5)


def test_explicit_sigma_used():
    X, _ = blobs()
    model = LaplacianEigenmaps(n_neighbors=5, sigma=2.0).fit(X)
    assert model.sigma_ == 2.0


def test_fit_returns_self_and_sets_embedding():
    X, _ = blobs()
    model = LaplacianEigenmaps()
    assert model.fit(X) is model
    assert model.embedding_.shape == (100, 2)


def test_invalid_params():
    for kwargs in [
    {"n_components": 0}, {"n_components": 1.5}, {"n_neighbors": 0}, {"sigma": -1},
]:
        with pytest.raises(ValueError):
            LaplacianEigenmaps(**kwargs)


def test_too_many_components():
    X, _ = blobs()
    with pytest.raises(ValueError, match="n_components"):
        LaplacianEigenmaps(n_components=100).fit(X)


def test_too_many_neighbors():
    X, _ = blobs()
    with pytest.raises(ValueError, match="n_neighbors"):
        LaplacianEigenmaps(n_neighbors=100).fit(X)


def test_non_finite_rejected():
    X, _ = blobs()
    X[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        LaplacianEigenmaps().fit(X)


def test_too_few_samples():
    with pytest.raises(ValueError, match="at least 3"):
        LaplacianEigenmaps().fit(np.zeros((2, 3)))


def test_1d_rejected():
    with pytest.raises(ValueError, match="2-D"):
        LaplacianEigenmaps().fit(np.zeros(10))
