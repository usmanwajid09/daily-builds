"""Nyström low-rank approximation of an RBF kernel matrix (numpy only).

The exact RBF kernel matrix for ``n`` points is ``n x n``, which is too
large to build or factor when ``n`` is big.  The Nyström method picks
``m << n`` landmark points, eigendecomposes only the small ``m x m``
landmark kernel ``W``, and embeds every point as

    z(x) = k(x, landmarks) @ U @ diag(1 / sqrt(eigenvalues))

where ``W = U diag(eigenvalues) U^T``.  Inner products ``z(x) . z(y)``
then approximate the exact kernel ``k(x, y)``, so a linear model on
``z`` behaves like a kernel model at a fraction of the cost.
"""

from __future__ import annotations

import numpy as np


def _validate_matrix(X, name="X"):
    """Return ``X`` as a finite 2-D float array, or raise ValueError."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must have at least one row and one column")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def rbf_kernel(X, Y, gamma):
    """Exact RBF kernel ``exp(-gamma * ||x - y||^2)`` between rows of X, Y."""
    X = _validate_matrix(X, "X")
    Y = _validate_matrix(Y, "Y")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(
            f"X and Y must have the same number of features, "
            f"got {X.shape[1]} and {Y.shape[1]}"
        )
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"gamma must be a positive number, got {gamma}")
    x_sq = np.sum(X ** 2, axis=1)[:, None]
    y_sq = np.sum(Y ** 2, axis=1)[None, :]
    dist_sq = np.maximum(x_sq + y_sq - 2.0 * (X @ Y.T), 0.0)
    return np.exp(-gamma * dist_sq)


class NystromApproximation:
    """Low-rank RBF kernel feature map built from sampled landmarks.

    Parameters
    ----------
    n_components : int
        Number of landmark points to sample (the rank of the
        approximation, before tiny eigenvalues are dropped).
    gamma : float, optional
        RBF bandwidth.  Defaults to ``1 / n_features`` at fit time.
    random_state : int, optional
        Seed for landmark sampling, for reproducibility.
    """

    def __init__(self, n_components=100, gamma=None, random_state=None):
        if isinstance(n_components, bool) or not isinstance(
            n_components, (int, np.integer)
        ):
            raise ValueError(
                f"n_components must be a positive integer, got {n_components!r}"
            )
        if n_components < 1:
            raise ValueError(
                f"n_components must be a positive integer, got {n_components}"
            )
        if gamma is not None and (not np.isfinite(gamma) or gamma <= 0):
            raise ValueError(f"gamma must be positive or None, got {gamma}")
        self.n_components = int(n_components)
        self.gamma = gamma
        self.random_state = random_state

    # -- fitting -----------------------------------------------------
    def fit(self, X):
        """Sample landmarks from ``X`` and build the normalisation matrix."""
        X = _validate_matrix(X)
        n_samples, n_features = X.shape
        if self.n_components > n_samples:
            raise ValueError(
                f"n_components ({self.n_components}) cannot exceed the "
                f"number of samples ({n_samples})"
            )
        self.n_features_in_ = n_features
        self.gamma_ = float(self.gamma) if self.gamma is not None else 1.0 / n_features

        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(n_samples, size=self.n_components, replace=False)
        idx.sort()
        self.landmark_indices_ = idx
        self.components_ = X[idx].copy()  # the landmark points

        # Eigendecompose the landmark kernel W (symmetric PSD).
        W = rbf_kernel(self.components_, self.components_, self.gamma_)
        eigenvalues, eigenvectors = np.linalg.eigh(W)
        # eigh returns ascending order; flip to descending.
        eigenvalues = eigenvalues[::-1]
        eigenvectors = eigenvectors[:, ::-1]
        # Drop (numerically) zero directions: dividing by sqrt of a
        # ~0 eigenvalue would blow up without adding signal.
        keep = eigenvalues > 1e-12
        if not np.any(keep):
            raise ValueError("landmark kernel is degenerate; try a smaller gamma")
        self.eigenvalues_ = eigenvalues[keep]
        self.normalization_ = eigenvectors[:, keep] / np.sqrt(self.eigenvalues_)
        return self

    def _check_fitted(self, X):
        if not hasattr(self, "components_"):
            raise ValueError("NystromApproximation is not fitted yet; call fit(X) first")
        X = _validate_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}"
            )
        return X

    # -- use ---------------------------------------------------------
    def transform(self, X):
        """Map ``X`` to explicit features whose dot products ≈ the kernel."""
        X = self._check_fitted(X)
        K_xl = rbf_kernel(X, self.components_, self.gamma_)
        return K_xl @ self.normalization_

    def fit_transform(self, X):
        """Fit on ``X`` and return its Nyström features."""
        return self.fit(X).transform(X)

    def approximate_kernel(self, X, Y=None):
        """Approximate RBF kernel between ``X`` and ``Y`` (default ``X``)."""
        Z_x = self.transform(X)
        Z_y = Z_x if Y is None else self.transform(Y)
        return Z_x @ Z_y.T

    def reconstruction_error(self, X):
        """Relative Frobenius error ``||K - K_approx||_F / ||K||_F`` on X."""
        X = self._check_fitted(X)
        exact = rbf_kernel(X, X, self.gamma_)
        approx = self.approximate_kernel(X)
        denom = np.linalg.norm(exact)
        if denom == 0:
            raise ValueError("exact kernel matrix has zero norm")
        return float(np.linalg.norm(exact - approx) / denom)
