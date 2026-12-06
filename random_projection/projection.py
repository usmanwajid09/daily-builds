"""Random projection dimensionality reduction, from scratch with numpy only.

Gaussian random projection and sparse (Achlioptas) random projection, with
the Johnson-Lindenstrauss bound on how many dimensions are needed to keep
pairwise distances approximately intact.
"""

import math

import numpy as np


def johnson_lindenstrauss_min_dim(n_samples, eps):
    """Minimum embedding dimension from the Johnson-Lindenstrauss lemma.

    Returns ``int(max(1, ceil(4 * ln(n) / (eps**2 / 2 - eps**3 / 3))))``:
    projecting ``n_samples`` points into this many dimensions preserves
    every pairwise distance to within a factor of ``(1 +/- eps)`` with
    high probability.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, (int, np.integer)):
        raise ValueError("n_samples must be an integer >= 2")
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    if isinstance(eps, bool) or not isinstance(eps, (int, float, np.floating)):
        raise ValueError("eps must be a number in (0, 1)")
    if not 0 < eps < 1:
        raise ValueError("eps must be in (0, 1)")
    denom = eps ** 2 / 2 - eps ** 3 / 3
    return int(max(1, math.ceil(4 * math.log(n_samples) / denom)))


def _validate_n_components(n_components):
    if isinstance(n_components, bool) or not isinstance(
        n_components, (int, np.integer)
    ):
        raise ValueError("n_components must be a positive integer")
    if n_components <= 0:
        raise ValueError("n_components must be a positive integer")


def _validate_X(X, n_features=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(
            f"X has {X.shape[1]} features, but fit was called with "
            f"{n_features} features"
        )
    return X


def _check_fitted(obj):
    if not hasattr(obj, "components_"):
        raise ValueError("transform called before fit: call fit(X) first")


class GaussianRandomProjection:
    """Gaussian random projection: R ~ N(0, 1 / n_components).

    Each entry of the projection matrix is drawn from a standard normal
    and scaled by ``1 / sqrt(n_components)``, so the expected squared
    norm of a projected vector equals the squared norm of the original.
    """

    def __init__(self, n_components, random_state=None):
        _validate_n_components(n_components)
        self.n_components = int(n_components)
        self.random_state = random_state

    def fit(self, X):
        X = _validate_X(X)
        rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]
        self.components_ = (
            rng.standard_normal((self.n_components, n_features))
            / math.sqrt(self.n_components)
        )
        self.n_features_in_ = n_features
        return self

    def transform(self, X):
        _check_fitted(self)
        X = _validate_X(X, n_features=self.n_features_in_)
        return X @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class SparseRandomProjection:
    """Sparse (Achlioptas) random projection.

    Each entry of the projection matrix is ``+sqrt(s / n_components)``
    with probability ``1 / (2s)``, ``-sqrt(s / n_components)`` with
    probability ``1 / (2s)``, and ``0`` otherwise, where ``s = 3`` by
    default (``density="auto"``) or ``s = 1 / density`` when a density
    is given. Most entries are zero, so the projection is a sparse
    matrix multiplication — much cheaper than the dense Gaussian one —
    while the same Johnson-Lindenstrauss guarantees still hold.
    """

    def __init__(self, n_components, density="auto", random_state=None):
        _validate_n_components(n_components)
        if density != "auto":
            if isinstance(density, bool) or not isinstance(
                density, (int, float, np.floating)
            ):
                raise ValueError('density must be in (0, 1] or "auto"')
            if not 0 < density <= 1:
                raise ValueError('density must be in (0, 1] or "auto"')
        self.n_components = int(n_components)
        self.density = density
        self.random_state = random_state

    def fit(self, X):
        X = _validate_X(X)
        rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]
        s = 3.0 if self.density == "auto" else 1.0 / float(self.density)
        # Achlioptas entries: +/-sqrt(s / k) with prob 1/(2s) each, else 0.
        scale = math.sqrt(s / self.n_components)
        draws = rng.random((self.n_components, n_features))
        components = np.zeros((self.n_components, n_features))
        components[draws < 1.0 / (2 * s)] = scale
        components[draws > 1.0 - 1.0 / (2 * s)] = -scale
        self.components_ = components
        self.n_features_in_ = n_features
        return self

    def transform(self, X):
        _check_fitted(self)
        X = _validate_X(X, n_features=self.n_features_in_)
        return X @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
