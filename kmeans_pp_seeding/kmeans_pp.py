"""k-means with k-means++ seeding, from scratch (numpy only).

Plain k-means (Lloyd's algorithm) is only as good as its starting
centres: two initial centres inside the same natural cluster usually
means a merged cluster and a split one.  k-means++ (Arthur &
Vassilvitskii, 2007) seeds centres one at a time, choosing each new
centre from the data with probability proportional to its squared
distance to the nearest centre already chosen.  That spreads the seeds
out and gives an O(log k) approximation guarantee on the inertia.
"""

import numpy as np


def _check_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


def _sq_dists(X, C):
    """Squared Euclidean distances, shape (n_samples, n_centres)."""
    # Clip: the expansion can give tiny negative values by rounding.
    return np.maximum(np.sum(X ** 2, axis=1)[:, None]
                      - 2.0 * X @ C.T
                      + np.sum(C ** 2, axis=1)[None, :], 0.0)


def kmeans_plusplus_init(X, n_clusters, rng):
    """Pick ``n_clusters`` seed centres from rows of X, k-means++ style.

    First centre uniform at random; each later centre sampled with
    probability proportional to its squared distance to the nearest
    centre chosen so far.  If every remaining point coincides with a
    chosen centre (all distances zero), fall back to uniform choice.
    """
    X = _check_X(X)
    if not 1 <= n_clusters <= X.shape[0]:
        raise ValueError(
            f"n_clusters={n_clusters} must be between 1 and "
            f"n_samples={X.shape[0]}")
    n = X.shape[0]
    centers = np.empty((n_clusters, X.shape[1]))
    centers[0] = X[rng.integers(n)]
    closest_sq = _sq_dists(X, centers[:1])[:, 0]
    for c in range(1, n_clusters):
        total = closest_sq.sum()
        if total <= 0:
            idx = rng.integers(n)
        else:
            idx = rng.choice(n, p=closest_sq / total)
        centers[c] = X[idx]
        closest_sq = np.minimum(closest_sq, _sq_dists(X, centers[c:c + 1])[:, 0])
    return centers


class KMeansPP:
    """k-means (Lloyd iterations) with k-means++ or random seeding.

    Parameters
    ----------
    n_clusters : int
    init : {"k-means++", "random"}
    max_iter : int, maximum Lloyd iterations per run.
    tol : float, stop when centres move less than this (Frobenius norm).
    n_init : int, independent runs; the lowest-inertia result is kept.
    random_state : int or None, seed for reproducibility.
    """

    def __init__(self, n_clusters=8, init="k-means++", max_iter=300,
                 tol=1e-4, n_init=1, random_state=None):
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if init not in ("k-means++", "random"):
            raise ValueError(f"init must be 'k-means++' or 'random', got {init!r}")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if tol < 0:
            raise ValueError("tol must be non-negative")
        if n_init < 1:
            raise ValueError("n_init must be at least 1")
        self.n_clusters = int(n_clusters)
        self.init = init
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.n_init = int(n_init)
        self.random_state = random_state

    def _initial_centers(self, X, rng):
        if self.init == "k-means++":
            return kmeans_plusplus_init(X, self.n_clusters, rng)
        idx = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[idx].copy()

    def _lloyd(self, X, centers):
        for it in range(1, self.max_iter + 1):
            labels = np.argmin(_sq_dists(X, centers), axis=1)
            new = centers.copy()
            for c in range(self.n_clusters):
                members = X[labels == c]
                if len(members):
                    new[c] = members.mean(axis=0)
                else:
                    # Empty cluster: restart it at the worst-served point.
                    d = _sq_dists(X, centers)[np.arange(len(X)), labels]
                    new[c] = X[np.argmax(d)]
            shift = np.linalg.norm(new - centers)
            centers = new
            if shift <= self.tol:
                break
        labels = np.argmin(_sq_dists(X, centers), axis=1)
        inertia = float(_sq_dists(X, centers)[np.arange(len(X)), labels].sum())
        return centers, labels, inertia, it

    def fit(self, X):
        X = _check_X(X)
        if self.n_clusters > X.shape[0]:
            raise ValueError(
                f"n_clusters={self.n_clusters} exceeds n_samples={X.shape[0]}")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            initial = self._initial_centers(X, rng)
            centers, labels, inertia, n_iter = self._lloyd(X, initial)
            if best is None or inertia < best[2]:
                best = (centers, labels, inertia, n_iter, initial)
        (self.cluster_centers_, self.labels_, self.inertia_,
         self.n_iter_, self.initial_centers_) = best
        self.n_features_in_ = X.shape[1]
        return self

    def _check_fitted(self):
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("KMeansPP is not fitted yet; call fit first")

    def predict(self, X):
        """Index of the nearest centre for each sample."""
        self._check_fitted()
        X = _check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return np.argmin(_sq_dists(X, self.cluster_centers_), axis=1)

    def fit_predict(self, X):
        return self.fit(X).labels_
