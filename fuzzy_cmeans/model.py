"""Fuzzy c-means clustering from scratch (numpy only).

Each point gets a *membership* in every cluster (values in [0, 1] summing
to 1 per point) instead of a single hard label. The fuzzifier ``m > 1``
controls how soft the assignment is: ``m -> 1`` recovers hard k-means,
larger ``m`` spreads membership more evenly.
"""
import numpy as np


class FuzzyCMeans:
    """Fuzzy c-means clustering.

    Parameters
    ----------
    n_clusters : int
        Number of clusters (>= 2).
    m : float
        Fuzzifier, must be > 1. Typical value is 2.0.
    max_iter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance on the change in the objective.
    random_state : int or None
        Seed for the random membership initialisation.
    """

    def __init__(self, n_clusters=3, m=2.0, max_iter=300, tol=1e-5,
                 random_state=None):
        if not isinstance(n_clusters, (int, np.integer)) or n_clusters < 2:
            raise ValueError("n_clusters must be an integer >= 2, "
                             f"got {n_clusters!r}")
        if not isinstance(m, (int, float)) or m <= 1:
            raise ValueError(f"fuzzifier m must be > 1, got {m!r}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
        if tol <= 0:
            raise ValueError(f"tol must be > 0, got {tol!r}")
        self.n_clusters = int(n_clusters)
        self.m = float(m)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = random_state
        self.cluster_centers_ = None
        self.membership_ = None
        self.labels_ = None
        self.objective_ = None
        self.n_iter_ = 0

    @staticmethod
    def _validate_X(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if X.shape[0] < 1:
            raise ValueError("X must contain at least 1 sample")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        return X

    def _update_centers(self, X, U):
        Um = U ** self.m
        denom = Um.sum(axis=0)  # (n_clusters,)
        if np.any(denom == 0):
            raise ValueError("an empty cluster appeared; try a different "
                             "random_state or fewer clusters")
        return (Um.T @ X) / denom[:, None]

    def _update_membership(self, X, centers):
        # distances (n_samples, n_clusters)
        diff = X[:, None, :] - centers[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=2))
        # A point exactly on a centre gets membership 1 there, 0 elsewhere.
        exact = dist == 0.0
        U = np.zeros_like(dist)
        rows_with_exact = np.any(exact, axis=1)
        if np.any(rows_with_exact):
            U[rows_with_exact] = exact[rows_with_exact].astype(float)
        rest = ~rows_with_exact
        if np.any(rest):
            d = dist[rest]
            exponent = 2.0 / (self.m - 1.0)
            ratio = (d[:, :, None] / d[:, None, :]) ** exponent
            U[rest] = 1.0 / ratio.sum(axis=2)
        return U

    def fit(self, X):
        X = self._validate_X(X)
        n_samples = X.shape[0]
        if self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters ({self.n_clusters}) cannot exceed n_samples "
                f"({n_samples})")
        rng = np.random.default_rng(self.random_state)
        U = rng.random((n_samples, self.n_clusters))
        U = U / U.sum(axis=1, keepdims=True)
        prev_obj = np.inf
        for it in range(1, self.max_iter + 1):
            centers = self._update_centers(X, U)
            U = self._update_membership(X, centers)
            diff = X[:, None, :] - centers[None, :, :]
            dist2 = (diff ** 2).sum(axis=2)
            obj = float(np.sum((U ** self.m) * dist2))
            self.n_iter_ = it
            if abs(prev_obj - obj) < self.tol:
                break
            prev_obj = obj
        self.cluster_centers_ = centers
        self.membership_ = U
        self.labels_ = np.argmax(U, axis=1)
        self.objective_ = float(obj)
        return self

    def predict_membership(self, X):
        """Membership matrix for new points (rows sum to 1)."""
        if self.cluster_centers_ is None:
            raise ValueError("model is not fitted yet; call fit() first")
        X = self._validate_X(X)
        return self._update_membership(X, self.cluster_centers_)

    def predict(self, X):
        """Hard labels: the cluster with the highest membership."""
        return np.argmax(self.predict_membership(X), axis=1)

    def partition_coefficient(self):
        """Partition coefficient in [1/k, 1]; closer to 1 = crisper clusters.

        PC = mean over samples of sum_j u_ij^2.
        """
        if self.membership_ is None:
            raise ValueError("model is not fitted yet; call fit() first")
        return float(np.mean(np.sum(self.membership_ ** 2, axis=1)))

    def partition_entropy(self):
        """Partition entropy in [0, log k]; closer to 0 = crisper clusters."""
        if self.membership_ is None:
            raise ValueError("model is not fitted yet; call fit() first")
        U = np.clip(self.membership_, 1e-12, 1.0)
        return float(-np.mean(np.sum(U * np.log(U), axis=1)))
