import numpy as np
import pytest
from isomap_embedding.isomap import Isomap


def swiss_roll(n=250, seed=0):
    rng = np.random.default_rng(seed)
    t = rng.uniform(1.5 * np.pi, 4.5 * np.pi, n)
    h = rng.uniform(0, 8, n)
    return np.column_stack([t * np.cos(t), h, t * np.sin(t)]), t, h


def flat_sheet(n=150, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 5, (n, 2))


def test_embedding_shape():
    X, _, _ = swiss_roll()
    emb = Isomap(n_components=2, n_neighbors=8).fit_transform(X)
    assert emb.shape == (len(X), 2) and np.all(np.isfinite(emb))


def test_unrolls_swiss_roll():
    X, t, _ = swiss_roll()
    emb = Isomap(n_components=2, n_neighbors=8).fit_transform(X)
    corrs = [abs(np.corrcoef(emb[:, j], t)[0, 1]) for j in range(2)]
    assert max(corrs) > 0.85


def test_flat_data_low_stress():
    emb_model = Isomap(n_components=2, n_neighbors=6).fit(flat_sheet())
    assert emb_model.stress_ < 0.15


def test_geodesic_at_least_euclidean():
    X, _, _ = swiss_roll(n=120)
    iso = Isomap(n_neighbors=6).fit(X)
    sq = np.sum(X ** 2, axis=1)
    euclid = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * X @ X.T, 0))
    assert np.all(iso.geodesic_distances_ >= euclid - 1e-6)


def test_geodesic_symmetric_zero_diagonal():
    iso = Isomap(n_neighbors=5).fit(flat_sheet())
    G = iso.geodesic_distances_
    assert np.allclose(G, G.T) and np.allclose(np.diag(G), 0)


def test_embedding_centered():
    emb = Isomap(n_neighbors=6).fit_transform(flat_sheet())
    assert np.allclose(emb.mean(axis=0), 0, atol=1e-6)


def test_one_component():
    emb = Isomap(n_components=1, n_neighbors=6).fit_transform(flat_sheet())
    assert emb.shape[1] == 1


def test_transform_new_points_shape_and_finite():
    X, _, _ = swiss_roll()
    iso = Isomap(n_components=2, n_neighbors=8).fit(X)
    new = iso.transform(X[:10] + 0.01)
    assert new.shape == (10, 2) and np.all(np.isfinite(new))


def test_transform_recovers_training_points_approx():
    X = flat_sheet()
    iso = Isomap(n_components=2, n_neighbors=8).fit(X)
    approx = iso.transform(X)
    # Scale-free check: embedded pairwise distances should correlate strongly.
    def dists(A):
        sq = np.sum(A ** 2, axis=1)
        return np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * A @ A.T, 0)).ravel()
    assert np.corrcoef(dists(approx), dists(iso.embedding_))[0, 1] > 0.9


def test_disconnected_graph_raises():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal([0, 0], 0.01, (10, 2)), rng.normal([100, 100], 0.01, (10, 2))])
    with pytest.raises(ValueError, match="disconnected"):
        Isomap(n_neighbors=2).fit(X)


def test_invalid_hyperparams():
    with pytest.raises(ValueError):
        Isomap(n_components=0)
    with pytest.raises(ValueError):
        Isomap(n_neighbors=0)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Isomap(n_neighbors=10).fit(np.zeros((5, 2)))  # neighbours >= samples
    with pytest.raises(ValueError):
        Isomap().fit(np.zeros(10))
    with pytest.raises(ValueError):
        Isomap().fit(np.full((20, 2), np.nan))


def test_transform_before_fit_and_wrong_features():
    X = flat_sheet()
    with pytest.raises(ValueError):
        Isomap().transform(X)
    iso = Isomap(n_neighbors=5).fit(X)
    with pytest.raises(ValueError):
        iso.transform(np.zeros((3, 4)))
