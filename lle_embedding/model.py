"""Locally Linear Embedding (LLE) from scratch (numpy only).

LLE (Roweis & Saul, 2000) is a nonlinear dimensionality-reduction
method: each point is reconstructed as a weighted combination of its
k nearest neighbours, and the low-dimensional embedding is chosen so
that the same reconstruction weights work as well as possible there.
"""

import numpy as np

__all__ = [
    "make_swiss_roll",
    "make_s_curve",
    "k_nearest_neighbours",
    "reconstruction_weights",
    "lle",
    "neighbour_preservation",
]


def make_swiss_roll(n=500, noise=0.0, seed=0):
    """Swiss-roll manifold: (n, 3) points.

    t ~ U(1.5*pi, 4.5*pi); x = t*cos(t), y ~ U(0, 21), z = t*sin(t).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n!r}")
    if noise < 0:
        raise ValueError(f"noise must be >= 0, got {noise!r}")
    rng = np.random.default_rng(seed)
    t = rng.uniform(1.5 * np.pi, 4.5 * np.pi, size=n)
    y = rng.uniform(0, 21, size=n)
    X = np.column_stack([t * np.cos(t), y, t * np.sin(t)])
    if noise:
        X = X + rng.normal(0, noise, size=X.shape)
    return X


def make_s_curve(n=500, noise=0.0, seed=0):
    """S-curve manifold: (n, 3) points.

    t ~ U(-1.5*pi, 1.5*pi); x = sin(t), y ~ U(0, 2), z = sign(t)*(cos(t)-1).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n!r}")
    if noise < 0:
        raise ValueError(f"noise must be >= 0, got {noise!r}")
    rng = np.random.default_rng(seed)
    t = rng.uniform(-1.5 * np.pi, 1.5 * np.pi, size=n)
    y = rng.uniform(0, 2, size=n)
    X = np.column_stack([np.sin(t), y, np.sign(t) * (np.cos(t) - 1)])
    if noise:
        X = X + rng.normal(0, noise, size=X.shape)
    return X


def _pairwise_sq_dists(X):
    sq = np.sum(X * X, axis=1)
    D = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    return np.maximum(D, 0.0)


def k_nearest_neighbours(X, k):
    """Indices of the k nearest neighbours of each point (excluding self).

    Returns an (n, k) int array. Ties are broken by index order.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    n = X.shape[0]
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive int, got {k!r}")
    if k >= n:
        raise ValueError(f"k ({k}) must be smaller than n ({n})")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or inf")
    D = _pairwise_sq_dists(X)
    np.fill_diagonal(D, np.inf)  # exclude self
    # argpartition is faster, then sort each row by distance
    idx = np.argpartition(D, k, axis=1)[:, :k]
    rows = np.arange(n)[:, None]
    order = np.argsort(D[rows, idx], axis=1)
    return idx[rows, order]


def reconstruction_weights(X, neighbours, reg=1e-3):
    """Optimal LLE reconstruction weights W (sparse, shape (n, n)).

    For each point x_i, the weights over its k neighbours minimise
    ||x_i - sum_j w_ij x_j||^2 subject to sum_j w_ij = 1. The local
    Gram matrix is regularised by ``reg * trace(G)`` so the system is
    always solvable (also handles k > ambient dimension).
    """
    X = np.asarray(X, dtype=float)
    neighbours = np.asarray(neighbours)
    n, d = X.shape
    if neighbours.shape != (n, neighbours.shape[1]):
        raise ValueError(
            f"neighbours must have shape (n={n}, k), got {neighbours.shape}")
    k = neighbours.shape[1]
    if reg < 0:
        raise ValueError(f"reg must be >= 0, got {reg!r}")
    W = np.zeros((n, n))
    for i in range(n):
        Z = X[neighbours[i]] - X[i]  # (k, d) neighbour offsets
        G = Z @ Z.T                  # local Gram matrix (k, k)
        G = G + reg * np.trace(G) * np.eye(k) + 1e-12 * np.eye(k)
        try:
            w = np.linalg.solve(G, np.ones(k))
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(G, np.ones(k), rcond=None)[0]
        w = w / w.sum()
        W[i, neighbours[i]] = w
    return W


def lle(X, n_components=2, k=12, reg=1e-3):
    """Locally Linear Embedding.

    Parameters
    ----------
    X : (n, d) array
    n_components : int
        Target dimension (< d, and < n).
    k : int
        Number of neighbours per point.
    reg : float
        Regularisation for the weight solve.

    Returns (Y, eigenvalues): Y is the (n, n_components) embedding
    (columns are unit-norm eigenvectors), eigenvalues are the
    n_components + 1 smallest eigenvalues of M = (I - W)^T (I - W)
    (the first, ~0, is the discarded constant eigenvector).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    n, d = X.shape
    if not isinstance(n_components, int) or n_components < 1:
        raise ValueError(f"n_components must be a positive int, got {n_components!r}")
    if n_components >= min(n, d):
        raise ValueError(
            f"n_components ({n_components}) must be < min(n, d) = {min(n, d)}")
    neighbours = k_nearest_neighbours(X, k)
    W = reconstruction_weights(X, neighbours, reg=reg)
    M = (np.eye(n) - W).T @ (np.eye(n) - W)
    M = 0.5 * (M + M.T)  # guard against tiny asymmetry
    eigvals, eigvecs = np.linalg.eigh(M)
    # smallest eigenvalue (~0) belongs to the constant vector; skip it
    Y = eigvecs[:, 1:n_components + 1]
    return Y, eigvals[:n_components + 1]


def neighbour_preservation(X, Y, k=10):
    """Fraction of each point's k nearest neighbours (in X) that stay
    among its k nearest neighbours in the embedding Y.

    A value near 1 means local structure is preserved; random
    embeddings score about k / (n - 1).
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"X and Y must have the same number of points, got "
            f"{X.shape[0]} and {Y.shape[0]}")
    n = X.shape[0]
    if not isinstance(k, int) or k < 1 or k >= n:
        raise ValueError(f"k must satisfy 1 <= k < n ({n}), got {k!r}")
    nx = k_nearest_neighbours(X, k)
    ny = k_nearest_neighbours(Y, k)
    hits = 0
    for i in range(n):
        hits += len(set(nx[i].tolist()) & set(ny[i].tolist()))
    return hits / (n * k)
