"""Demo: random projection preserves pairwise distances (Johnson-Lindenstrauss).

Generates 500 points in 100-D, computes the JL minimum dimension for
eps=0.3, projects with both Gaussian and sparse (Achlioptas) projectors,
and reports the relative pairwise-distance distortion on random pairs.
Runnable from any working directory.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from random_projection.projection import (
    GaussianRandomProjection,
    SparseRandomProjection,
    johnson_lindenstrauss_min_dim,
)


def _pairwise_distortion(X, Z, n_pairs=2000, seed=0):
    """Max and mean relative error of pairwise distances on random pairs."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    d_orig = np.linalg.norm(X[i] - X[j], axis=1)
    d_proj = np.linalg.norm(Z[i] - Z[j], axis=1)
    rel = np.abs(d_proj - d_orig) / d_orig
    return float(rel.max()), float(rel.mean())


def main():
    rng = np.random.default_rng(42)
    n_samples, n_features, eps = 500, 100, 0.3
    X = rng.standard_normal((n_samples, n_features))

    k = johnson_lindenstrauss_min_dim(n_samples, eps)
    print(f"Samples: {n_samples}, original dims: {n_features}, eps: {eps}")
    print(f"Johnson-Lindenstrauss min dim for eps={eps}: {k}")

    for name, projector in [
        ("Gaussian", GaussianRandomProjection(n_components=k, random_state=0)),
        ("Sparse (Achlioptas)", SparseRandomProjection(n_components=k, random_state=0)),
    ]:
        Z = projector.fit_transform(X)
        max_err, mean_err = _pairwise_distortion(X, Z)
        print(f"{name}: projected shape {Z.shape}")
        print(f"  max relative distance error: {max_err:.4f}")
        print(f"  mean relative distance error: {mean_err:.4f}")


if __name__ == "__main__":
    main()
