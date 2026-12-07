"""Kernel k-means, from scratch (numpy only).

Plain k-means can only carve space with straight boundaries, so it
fails on rings/moons.  Kernel k-means runs Lloyd's algorithm in a
feature space defined implicitly by a kernel K: cluster centroids live
in that space and are never formed explicitly, because the squared
distance from point i to cluster C's centroid expands into kernel
terms only:

    d(i, C) = K_ii - (2/|C|) * sum_{j in C} K_ij
                   + (1/|C|^2) * sum_{j,l in C} K_jl

With an RBF kernel this clusters along the data manifold.  A
precomputed kernel matrix can be supplied directly (then ``predict``
for new points is impossible and raises).
"""

import numpy as np


def _check_X(X, n_features=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(
            f"X has {X.shape[1]} features, expected {n_features}")
    return X


class KernelKMeans:
    """k-means in kernel feature space.

    Parameters
    ----------
    n_clusters : int
    kernel : {"rbf", "linear", "polynomial", "precomputed"}
    gamma : float, RBF/polynomial coefficient.  None means 1/n_features.
    degree, coef0 : polynomial kernel (gamma <x,z> + coef0) ** degree.
    max_iter : int, Lloyd iterations per run.
    n_init : int, independent runs; lowest inertia kept.
    random_state : int or None.

    Attributes
    ----------
    labels_, inertia_ (sum of squared feature-space distances to the
    assigned centroid), n_iter_, cluster_sizes_.
    """

    def __init__(self, n_clusters=8, kernel="rbf", gamma=None, degree=3,
                 coef0=1.0, max_iter=100, n_init=1, random_state=None):
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if kernel not in ("rbf", "linear", "polynomial", "precomputed"):
            raise ValueError(f"unknown kernel {kernel!r}")
        if gamma is not None and gamma <= 0:
            raise ValueError("gamma must be positive")
        if degree < 1:
            raise ValueError("degree must be at least 1")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if n_init < 1:
            raise ValueError("n_init must be at least 1")
        self.n_clusters = int(n_clusters)
        self.kernel = kernel
        self.gamma = gamma
        self.degree = int(degree)
        self.coef0 = float(coef0)
        self.max_iter = int(max_iter)
        self.n_init = int(n_init)
        self.random_state = random_state

    def _kernel(self, X, Z):
        gamma = self.gamma if self.gamma is not None else 1.0 / X.shape[1]
        if self.kernel == "linear":
            return X @ Z.T
        if self.kernel == "polynomial":
            return (gamma * (X @ Z.T) + self.coef0) ** self.degree
        # rbf
        sq = (np.sum(X ** 2, axis=1)[:, None] - 2.0 * X @ Z.T
              + np.sum(Z ** 2, axis=1)[None, :])
        return np.exp(-gamma * np.maximum(sq, 0.0))

    def _distances(self, K, labels, K_diag=None):
        """Squared distance from each row point to each cluster centroid.

        K is (n_points, n_train); labels assigns the n_train points.
        """
        n_train = K.shape[1]
        # Membership matrix M (n_train, k), column-normalised by size.
        M = np.zeros((n_train, self.n_clusters))
        M[np.arange(n_train), labels] = 1.0
        sizes = M.sum(axis=0)
        if np.any(sizes == 0):
            raise ValueError("empty cluster encountered")
        # term2: (2/|C|) sum_j K_ij ; term3: centroid self-similarity.
        cross = K @ (M / sizes)
        centroid_sq = np.sum((M / sizes) * (self.K_ @ (M / sizes)), axis=0)
        diag = np.diag(self.K_) if K_diag is None else K_diag
        return diag[:, None] - 2.0 * cross + centroid_sq[None, :]

    def _lloyd(self, rng):
        n = self.K_.shape[0]
        labels = rng.integers(0, self.n_clusters, size=n)
        # Guarantee every cluster starts non-empty.
        labels[:self.n_clusters] = np.arange(self.n_clusters)
        rng.shuffle(labels)
        for it in range(1, self.max_iter + 1):
            dists = self._distances(self.K_, labels)
            new_labels = np.argmin(dists, axis=1)
            # Repair empty clusters with the worst-served points.
            for c in range(self.n_clusters):
                if not np.any(new_labels == c):
                    worst = np.argmax(dists[np.arange(n), new_labels])
                    new_labels[worst] = c
            if np.array_equal(new_labels, labels):
                labels = new_labels
                break
            labels = new_labels
        dists = self._distances(self.K_, labels)
        inertia = float(np.maximum(
            dists[np.arange(n), labels], 0.0).sum())
        return labels, inertia, it

    def fit(self, X):
        if self.kernel == "precomputed":
            K = np.asarray(X, dtype=float)
            if K.ndim != 2 or K.shape[0] != K.shape[1]:
                raise ValueError(
                    f"precomputed kernel must be square, got shape {K.shape}")
            if not np.all(np.isfinite(K)):
                raise ValueError("kernel matrix must contain only finite values")
            if not np.allclose(K, K.T, atol=1e-8):
                raise ValueError("kernel matrix must be symmetric")
            self.K_ = K
            self.X_train_ = None
        else:
            X = _check_X(X)
            self.X_train_ = X
            self.n_features_in_ = X.shape[1]
            self.K_ = self._kernel(X, X)
        n = self.K_.shape[0]
        if self.n_clusters > n:
            raise ValueError(
                f"n_clusters={self.n_clusters} exceeds n_samples={n}")
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            labels, inertia, n_iter = self._lloyd(rng)
            if best is None or inertia < best[1]:
                best = (labels, inertia, n_iter)
        self.labels_, self.inertia_, self.n_iter_ = best
        self.cluster_sizes_ = np.bincount(
            self.labels_, minlength=self.n_clusters)
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_

    def predict(self, X):
        """Assign new points to the nearest feature-space centroid."""
        if not hasattr(self, "labels_"):
            raise RuntimeError("KernelKMeans is not fitted yet; call fit first")
        if self.kernel == "precomputed":
            raise ValueError(
                "predict is not available with a precomputed kernel; "
                "use fit_predict on the full kernel matrix")
        X = _check_X(X, self.n_features_in_)
        K_cross = self._kernel(X, self.X_train_)
        gamma = self.gamma if self.gamma is not None else 1.0 / X.shape[1]
        if self.kernel == "rbf":
            diag = np.ones(X.shape[0])
        elif self.kernel == "linear":
            diag = np.sum(X ** 2, axis=1)
        else:
            diag = (gamma * np.sum(X ** 2, axis=1) + self.coef0) ** self.degree
        dists = self._distances(K_cross, self.labels_, K_diag=diag)
        return np.argmin(dists, axis=1)
