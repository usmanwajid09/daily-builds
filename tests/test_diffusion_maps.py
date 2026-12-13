"""Tests for diffusion_maps."""
import numpy as np
import pytest

from diffusion_maps.diffusion_maps import DiffusionMaps


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 0.5, (50, 2)), rng.normal([5, 5], 0.5, (50, 2))])
    return X, np.repeat([0, 1], 50)


def test_embedding_shape():
    X, _ = blobs()
    assert DiffusionMaps(n_components=2).fit_transform(X).shape == (100, 2)


def test_markov_rows_sum_to_one():
    X, _ = blobs()
    model = DiffusionMaps().fit(X)
    assert np.allclose(model.markov_matrix_.sum(axis=1), 1.0)
    assert np.all(model.markov_matrix_ >= 0)


def test_eigenvalues_in_unit_range_descending():
    X, _ = blobs()
    model = DiffusionMaps(n_components=3).fit(X)
    assert np.all(np.diff(model.eigenvalues_) <= 1e-10)
    assert np.all(np.abs(model.eigenvalues_) <= 1.0 + 1e-8)


def test_diffusion_distance_within_vs_between():
    X, _ = blobs()
    model = DiffusionMaps(n_components=2).fit(X)
    assert model.diffusion_distance(0, 1) < model.diffusion_distance(0, 50)
    assert model.diffusion_distance(3, 3) == 0.0
    assert model.diffusion_distance(0, 50) == pytest.approx(model.diffusion_distance(50, 0))


def test_clusters_separated():
    X, y = blobs()
    emb = DiffusionMaps(n_components=1).fit_transform(X)
    assert abs(emb[y == 0].mean() - emb[y == 1].mean()) > 5 * emb[y == 0].std()


def test_larger_t_shrinks_embedding():
    X, _ = blobs()
    e1 = DiffusionMaps(n_components=2, t=1).fit_transform(X)
    e5 = DiffusionMaps(n_components=2, t=5).fit_transform(X)
    assert np.abs(e5).max() <= np.abs(e1).max() + 1e-12


def test_alpha_endpoints_run():
    X, _ = blobs()
    for alpha in (0.0, 1.0):
        emb = DiffusionMaps(alpha=alpha).fit_transform(X)
        assert np.all(np.isfinite(emb))


def test_explicit_epsilon_used():
    X, _ = blobs()
    assert DiffusionMaps(epsilon=3.0).fit(X).epsilon_ == 3.0


def test_invalid_params():
    for kwargs in [
    {"n_components": 0}, {"alpha": -0.1}, {"alpha": 1.5},
    {"epsilon": 0}, {"t": -1}, {"t": 1.5},
]:
        with pytest.raises(ValueError):
            DiffusionMaps(**kwargs)


def test_too_many_components():
    X, _ = blobs()
    with pytest.raises(ValueError, match="n_components"):
        DiffusionMaps(n_components=100).fit(X)


def test_diffusion_distance_bad_index():
    X, _ = blobs()
    model = DiffusionMaps().fit(X)
    with pytest.raises(ValueError, match="index"):
        model.diffusion_distance(0, 100)
    with pytest.raises(ValueError, match="index"):
        model.diffusion_distance(-1, 0)


def test_diffusion_distance_before_fit():
    with pytest.raises(ValueError, match="not fitted"):
        DiffusionMaps().diffusion_distance(0, 1)


def test_non_finite_rejected():
    X, _ = blobs()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        DiffusionMaps().fit(X)


def test_1d_rejected():
    with pytest.raises(ValueError, match="2-D"):
        DiffusionMaps().fit(np.zeros(10))
