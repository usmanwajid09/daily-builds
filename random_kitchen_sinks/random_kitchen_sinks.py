"""Random Kitchen Sinks / Random Fourier Features (numpy only).

Rahimi & Recht (2007): for a shift-invariant kernel such as the RBF
kernel ``k(x, y) = exp(-gamma * ||x - y||^2)``, sampling random
frequencies ``w ~ N(0, 2 * gamma * I)`` and phases ``b ~ U(0, 2*pi)``
gives explicit features

    z(x) = sqrt(2 / D) * cos(x @ W + b)

whose inner product ``z(x) . z(y)`` is an unbiased estimate of
``k(x, y)``.  A linear model on ``z`` therefore approximates a kernel
machine while scaling linearly in the number of samples.
"""

from __future__ import annotations

import numpy as np


def _validate_matrix(X, name="X"):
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


class RandomKitchenSinks:
    """Random Fourier feature map approximating the RBF kernel.

    Parameters
    ----------
    n_components : int
        Number of random features ``D``.  Larger ``D`` tracks the exact
        kernel more closely (error shrinks roughly like ``1/sqrt(D)``).
    gamma : float, optional
        RBF bandwidth.  Defaults to ``1 / n_features`` at fit time.
    random_state : int, optional
        Seed for the random frequencies/phases, for reproducibility.
    """

    def __init__(self, n_components=200, gamma=None, random_state=None):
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

    def fit(self, X):
        """Draw random frequencies/phases sized for ``X``'s feature count.

        ``X`` itself is only used for its shape (and validation): the
        feature map does not depend on the data distribution.
        """
        X = _validate_matrix(X)
        self.n_features_in_ = X.shape[1]
        self.gamma_ = (
            float(self.gamma) if self.gamma is not None else 1.0 / self.n_features_in_
        )
        rng = np.random.default_rng(self.random_state)
        # Fourier transform of the RBF kernel is Gaussian with
        # variance 2*gamma per coordinate.
        self.random_weights_ = rng.normal(
            loc=0.0,
            scale=np.sqrt(2.0 * self.gamma_),
            size=(self.n_features_in_, self.n_components),
        )
        self.random_offset_ = rng.uniform(
            0.0, 2.0 * np.pi, size=self.n_components
        )
        return self

    def _check_fitted(self, X):
        if not hasattr(self, "random_weights_"):
            raise ValueError("RandomKitchenSinks is not fitted yet; call fit(X) first")
        X = _validate_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}"
            )
        return X

    def transform(self, X):
        """Map ``X`` to ``sqrt(2/D) * cos(X @ W + b)`` features."""
        X = self._check_fitted(X)
        projection = X @ self.random_weights_ + self.random_offset_
        return np.sqrt(2.0 / self.n_components) * np.cos(projection)

    def fit_transform(self, X):
        """Fit on ``X`` and return its random Fourier features."""
        return self.fit(X).transform(X)

    def approximate_kernel(self, X, Y=None):
        """Approximate RBF kernel between ``X`` and ``Y`` (default ``X``)."""
        Z_x = self.transform(X)
        Z_y = Z_x if Y is None else self.transform(Y)
        return Z_x @ Z_y.T

    def kernel_error(self, X, Y=None):
        """Relative Frobenius error of the approximation vs the exact kernel."""
        X = self._check_fitted(X)
        Y = X if Y is None else self._check_fitted(Y)
        exact = rbf_kernel(X, Y, self.gamma_)
        approx = self.approximate_kernel(X, Y)
        denom = np.linalg.norm(exact)
        if denom == 0:
            raise ValueError("exact kernel matrix has zero norm")
        return float(np.linalg.norm(exact - approx) / denom)


# The same method is widely known under this name.
RandomFourierFeatures = RandomKitchenSinks
