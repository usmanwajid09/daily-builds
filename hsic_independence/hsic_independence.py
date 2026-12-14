"""HSIC independence test with RBF kernels (numpy only).

The Hilbert-Schmidt Independence Criterion measures dependence between
two variables through their kernel matrices.  With RBF kernels ``K``
(for X) and ``L`` (for Y) and centering matrix ``H = I - 11^T / n``,
the biased estimator is

    HSIC = trace(K H L H) / (n - 1)^2

which is (in population) zero exactly when X and Y are independent,
and — unlike correlation — also detects non-linear dependence such as
``Y = X^2``.  Significance comes from a permutation test: shuffle the
rows of Y many times, recompute HSIC, and report how often the shuffled
statistic matches or beats the observed one.
"""

from __future__ import annotations

import numpy as np


def _validate_pair(X, Y):
    """Return X, Y as finite 2-D float arrays with the same row count.

    1-D inputs are treated as a single feature (column vector).
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    for name, arr in (("X", X), ("Y", Y)):
        if arr.ndim != 2:
            raise ValueError(f"{name} must be 1-D or 2-D, got shape {arr.shape}")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"{name} must have at least one row and one column")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(
            f"X and Y must have the same number of samples, "
            f"got {X.shape[0]} and {Y.shape[0]}"
        )
    if X.shape[0] < 4:
        raise ValueError(
            f"HSIC needs at least 4 paired samples, got {X.shape[0]}"
        )
    return X, Y


def _sq_distances(X):
    sq = np.sum(X ** 2, axis=1)
    return np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0)


def _median_gamma(X):
    """Median heuristic: gamma = 1 / (2 * median pairwise sq. distance)."""
    dist_sq = _sq_distances(X)
    upper = dist_sq[np.triu_indices(X.shape[0], k=1)]
    median = float(np.median(upper))
    if median <= 0:
        # All points (nearly) identical: fall back to 1 / n_features.
        return 1.0 / X.shape[1]
    return 1.0 / (2.0 * median)


def _centered_kernel(X, gamma):
    K = np.exp(-gamma * _sq_distances(X))
    n = X.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def _resolve_gamma(gamma, X, name):
    if gamma is None:
        return _median_gamma(X)
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(f"{name} must be positive or None, got {gamma}")
    return float(gamma)


def hsic_statistic(X, Y, gamma_x=None, gamma_y=None):
    """Biased HSIC statistic between paired samples ``X`` and ``Y``.

    ``gamma_x`` / ``gamma_y`` are RBF bandwidths; ``None`` selects the
    median heuristic per variable.  Larger values mean stronger
    dependence; the scale depends on the kernels, so compare against a
    permutation null (see :class:`HSICIndependenceTest`), not a fixed
    threshold.
    """
    X, Y = _validate_pair(X, Y)
    gx = _resolve_gamma(gamma_x, X, "gamma_x")
    gy = _resolve_gamma(gamma_y, Y, "gamma_y")
    Kc = _centered_kernel(X, gx)
    Lc = _centered_kernel(Y, gy)
    n = X.shape[0]
    # trace(K H L H) == sum of elementwise product of centered kernels.
    return float(np.sum(Kc * Lc) / (n - 1) ** 2)


class HSICIndependenceTest:
    """Permutation HSIC test of ``H0: X independent of Y``.

    Parameters
    ----------
    n_permutations : int
        Number of row shuffles used to build the null distribution.
    gamma_x, gamma_y : float, optional
        RBF bandwidths; ``None`` uses the median heuristic.
    random_state : int, optional
        Seed for the permutations, for reproducibility.
    """

    def __init__(self, n_permutations=200, gamma_x=None, gamma_y=None,
                 random_state=None):
        if isinstance(n_permutations, bool) or not isinstance(
            n_permutations, (int, np.integer)
        ):
            raise ValueError(
                f"n_permutations must be a positive integer, "
                f"got {n_permutations!r}"
            )
        if n_permutations < 1:
            raise ValueError(
                f"n_permutations must be a positive integer, got {n_permutations}"
            )
        for name, g in (("gamma_x", gamma_x), ("gamma_y", gamma_y)):
            if g is not None and (not np.isfinite(g) or g <= 0):
                raise ValueError(f"{name} must be positive or None, got {g}")
        self.n_permutations = int(n_permutations)
        self.gamma_x = gamma_x
        self.gamma_y = gamma_y
        self.random_state = random_state

    def fit(self, X, Y):
        """Run the test on paired samples; sets ``statistic_``/``p_value_``."""
        X, Y = _validate_pair(X, Y)
        n = X.shape[0]
        self.gamma_x_ = _resolve_gamma(self.gamma_x, X, "gamma_x")
        self.gamma_y_ = _resolve_gamma(self.gamma_y, Y, "gamma_y")
        Kc = _centered_kernel(X, self.gamma_x_)
        Lc = _centered_kernel(Y, self.gamma_y_)
        self.statistic_ = float(np.sum(Kc * Lc) / (n - 1) ** 2)

        rng = np.random.default_rng(self.random_state)
        null = np.empty(self.n_permutations)
        for i in range(self.n_permutations):
            perm = rng.permutation(n)
            # Shuffling Y's rows permutes L's rows and columns alike.
            null[i] = np.sum(Kc * Lc[np.ix_(perm, perm)]) / (n - 1) ** 2
        self.null_statistics_ = null
        # +1 smoothing: the observed pairing counts as one draw, so the
        # p-value can never be reported as exactly zero.
        exceedances = int(np.sum(null >= self.statistic_))
        self.p_value_ = (1 + exceedances) / (1 + self.n_permutations)
        return self

    def reject_independence(self, alpha=0.05):
        """True if the fitted p-value is at most ``alpha``."""
        if not hasattr(self, "p_value_"):
            raise ValueError("HSICIndependenceTest is not fitted yet; call fit(X, Y) first")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
        return bool(self.p_value_ <= alpha)


def hsic_independence_test(X, Y, n_permutations=200, gamma_x=None,
                           gamma_y=None, random_state=None):
    """Convenience wrapper returning ``(statistic, p_value)``."""
    test = HSICIndependenceTest(
        n_permutations=n_permutations, gamma_x=gamma_x, gamma_y=gamma_y,
        random_state=random_state,
    ).fit(X, Y)
    return test.statistic_, test.p_value_
