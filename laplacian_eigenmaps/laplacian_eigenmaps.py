"""Laplacian Eigenmaps: spectral dimensionality reduction on a kNN graph.

Build a k-nearest-neighbour graph with Gaussian edge weights, form the
symmetric normalised graph Laplacian

    L_sym = I - D^(-1/2) W D^(-1/2),

and embed each point using the eigenvectors of the smallest non-trivial
eigenvalues (the trivial eigenvector, eigenvalue ~0, is constant and is
skipped).  Points that are close on the graph stay close in the embedding,
so the method unrolls manifolds such as a Swiss roll or an S-curve and
separates well-separated clusters into distinct regions.
"""
import numpy as np


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be a 2-D array, got {X.ndim}-D")
    if X.shape[0] < 3 or X.shape[1] == 0:
        raise ValueError("X must have at least 3 samples and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


class LaplacianEigenmaps:
    """Laplacian Eigenmaps embedding.

    Parameters
    ----------
    n_components : int, default=2
        Embedding dimensionality; must be >= 1 and < n_samples.
    n_neighbors : int, default=5
        Neighbours per point in the kNN graph; 1 <= n_neighbors < n_samples.
    sigma : float or None, default=None
        Gaussian kernel width for edge weights ``exp(-d^2 / (2 sigma^2))``.
        When ``None``, the median kNN distance is used.
    """

    def __init__(self, n_components=2, n_neighbors=5, sigma=None):
        if not isinstance(n_components, (int, np.integer)) or n_components < 1:
            raise ValueError(f"n_components must be a positive integer, got {n_components!r}")
        if not isinstance(n_neighbors, (int, np.integer)) or n_neighbors < 1:
            raise ValueError(f"n_neighbors must be a positive integer, got {n_neighbors!r}")
        if sigma is not None and (
            not np.isscalar(sigma) or not np.isfinite(sigma) or sigma <= 0
        ):
            raise ValueError(f"sigma must be positive or None, got {sigma!r}")
        self.n_components = int(n_components)
        self.n_neighbors = int(n_neighbors)
        self.sigma = None if sigma is None else float(sigma)

    def _affinity(self, X):
        sq = np.sum(X ** 2, axis=1)
        dist2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0)
        np.fill_diagonal(dist2, np.inf)
        # Indices of the k nearest neighbours of each point.
        knn = np.argpartition(dist2, self.n_neighbors - 1, axis=1)[:, : self.n_neighbors]
        knn_dist2 = np.take_along_axis(dist2, knn, axis=1)
        if self.sigma is None:
            positive = knn_dist2[knn_dist2 > 0]
            sigma = float(np.sqrt(np.median(positive))) if positive.size else 1.0
        else:
            sigma = self.sigma
        self.sigma_ = sigma
        W = np.zeros_like(dist2)
        weights = np.exp(-knn_dist2 / (2.0 * sigma ** 2))
        np.put_along_axis(W, knn, weights, axis=1)
        # Symmetrise: keep an edge if either endpoint lists the other.
        return np.maximum(W, W.T)

    def fit(self, X):
        """Compute the embedding of ``X``; result in ``embedding_``."""
        X = _validate_X(X)
        n = X.shape[0]
        if self.n_components >= n:
            raise ValueError(
                f"n_components ({self.n_components}) must be < n_samples ({n})"
            )
        if self.n_neighbors >= n:
            raise ValueError(
                f"n_neighbors ({self.n_neighbors}) must be < n_samples ({n})"
            )
        W = self._affinity(X)
        self.affinity_ = W
        degrees = W.sum(axis=1)
        if np.any(degrees <= 0):
            raise ValueError("graph has isolated points; increase n_neighbors or sigma")
        d_inv_sqrt = 1.0 / np.sqrt(degrees)
        L = np.eye(n) - (d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :])
        L = 0.5 * (L + L.T)  # exact symmetry for eigh
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        # Skip the trivial (smallest, ~0) eigenvector.
        # Clip tiny negative values from floating-point error (range is [0, 2]).
        self.eigenvalues_ = np.clip(eigenvalues[1 : self.n_components + 1], 0.0, None)
        self.embedding_ = eigenvectors[:, 1 : self.n_components + 1]
        self.n_samples_ = n
        return self

    def fit_transform(self, X):
        """Fit and return the embedding, shape (n_samples, n_components)."""
        return self.fit(X).embedding_
