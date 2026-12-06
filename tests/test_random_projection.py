"""Tests for random_projection.projection."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from random_projection.projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
    johnson_lindenstrauss_min_dim,
)


def _data(seed=0, n=60, d=20):
    return np.random.default_rng(seed).standard_normal((n, d))


def _mean_rel_error(X, Z, seed=1, n_pairs=500):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(X), size=n_pairs)
    j = rng.integers(0, len(X), size=n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    d_orig = np.linalg.norm(X[i] - X[j], axis=1)
    d_proj = np.linalg.norm(Z[i] - Z[j], axis=1)
    return float(np.mean(np.abs(d_proj - d_orig) / d_orig))


def test_gaussian_output_shape():
    X = _data()
    Z = GaussianRandomProjection(n_components=5, random_state=0).fit_transform(X)
    assert Z.shape == (60, 5)


def test_sparse_output_shape():
    X = _data()
    Z = SparseRandomProjection(n_components=8, random_state=0).fit_transform(X)
    assert Z.shape == (60, 8)


def test_components_shape():
    X = _data()
    proj = GaussianRandomProjection(n_components=7, random_state=0).fit(X)
    assert proj.components_.shape == (7, 20)


def test_fit_transform_equals_fit_plus_transform():
    X = _data()
    proj = GaussianRandomProjection(n_components=5, random_state=3)
    Z1 = proj.fit_transform(X)
    proj2 = GaussianRandomProjection(n_components=5, random_state=3)
    Z2 = proj2.fit(X).transform(X)
    assert np.allclose(Z1, Z2)


def test_jl_min_dim_positive_int_and_grows_as_eps_shrinks():
    k_loose = johnson_lindenstrauss_min_dim(500, 0.5)
    k_tight = johnson_lindenstrauss_min_dim(500, 0.1)
    assert isinstance(k_loose, int) and k_loose >= 1
    assert isinstance(k_tight, int) and k_tight >= 1
    assert k_tight > k_loose
    assert johnson_lindenstrauss_min_dim(2, 0.9) >= 1


def test_transform_before_fit_raises():
    X = _data()
    with pytest.raises(ValueError):
        GaussianRandomProjection(n_components=5).transform(X)
    with pytest.raises(ValueError):
        SparseRandomProjection(n_components=5).transform(X)


def test_n_components_nonpositive_raises():
    with pytest.raises(ValueError):
        GaussianRandomProjection(n_components=0)
    with pytest.raises(ValueError):
        GaussianRandomProjection(n_components=-3)
    with pytest.raises(ValueError):
        SparseRandomProjection(n_components=0)


def test_eps_out_of_range_raises():
    for bad in (0, 1, -0.1, 1.5):
        with pytest.raises(ValueError):
            johnson_lindenstrauss_min_dim(100, bad)
    with pytest.raises(ValueError):
        johnson_lindenstrauss_min_dim(1, 0.3)


def test_density_out_of_range_raises():
    for bad in (0, -0.5, 1.5):
        with pytest.raises(ValueError):
            SparseRandomProjection(n_components=5, density=bad)


def test_reproducible_with_same_random_state():
    X = _data()
    Z1 = GaussianRandomProjection(n_components=5, random_state=7).fit_transform(X)
    Z2 = GaussianRandomProjection(n_components=5, random_state=7).fit_transform(X)
    assert np.allclose(Z1, Z2)
    S1 = SparseRandomProjection(n_components=5, random_state=7).fit(X).components_
    S2 = SparseRandomProjection(n_components=5, random_state=7).fit(X).components_
    assert np.array_equal(S1, S2)


def test_different_random_state_gives_different_components():
    X = _data()
    A = GaussianRandomProjection(n_components=5, random_state=1).fit(X).components_
    B = GaussianRandomProjection(n_components=5, random_state=2).fit(X).components_
    assert not np.allclose(A, B)


def test_pairwise_distances_approximately_preserved():
    # NOTE: projector seed must differ from the data seed (0): with the
    # same seed the random matrix is built from the data's own stream and
    # the distances are systematically inflated, not preserved.
    X = _data(seed=0, n=80, d=50)
    for cls in (GaussianRandomProjection, SparseRandomProjection):
        Z = cls(n_components=30, random_state=11).fit_transform(X)
        assert _mean_rel_error(X, Z) < 0.2


def test_sparse_components_contain_zeros():
    X = _data()
    proj = SparseRandomProjection(n_components=10, random_state=0).fit(X)
    frac_zero = float(np.mean(proj.components_ == 0))
    assert frac_zero > 0.5  # s=3 default: ~2/3 of entries are zero
    assert np.any(proj.components_ > 0) and np.any(proj.components_ < 0)


def test_sparse_density_parameter_changes_sparsity():
    X = _data()
    dense = SparseRandomProjection(n_components=10, density=1.0, random_state=0).fit(X)
    sparse = SparseRandomProjection(n_components=10, density=0.1, random_state=0).fit(X)
    assert float(np.mean(dense.components_ == 0)) < float(
        np.mean(sparse.components_ == 0)
    )


def test_1d_X_raises():
    X = np.random.default_rng(0).standard_normal(20)
    with pytest.raises(ValueError):
        GaussianRandomProjection(n_components=5).fit(X)
    with pytest.raises(ValueError):
        SparseRandomProjection(n_components=5).fit(X)


def test_transform_feature_mismatch_raises():
    X = _data()
    proj = GaussianRandomProjection(n_components=5, random_state=0).fit(X)
    with pytest.raises(ValueError):
        proj.transform(np.random.default_rng(1).standard_normal((10, 5)))
