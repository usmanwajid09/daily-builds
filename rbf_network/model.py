"""Radial Basis Function (RBF) network classifier (numpy only).

An RBF network has one hidden layer of Gaussian bumps centred on
prototypes found by k-means, with widths from the centre spacing, and
a linear (ridge) readout trained in closed form. It is a classic
shallow model: fast to train, strong on low-dimensional problems.
"""

import numpy as np

__all__ = [
    "kmeans",
    "RBFNetwork",
    "make_blobs",
]


def kmeans(X, n_clusters, max_iter=100, tol=1e-4, seed=0, n_init=10):
    """Lloyd's k-means with k-means++ initialisation.

    Runs ``n_init`` restarts and keeps the lowest-inertia result, as a
    single k-means++ draw can land in a poor local optimum.

    Returns (centres, labels): centres (n_clusters, d), labels (n,).
    Empty clusters are re-seeded to a random data point.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    n, d = X.shape
    if not isinstance(n_clusters, int) or n_clusters < 1:
        raise ValueError(f"n_clusters must be a positive int, got {n_clusters!r}")
    if n_clusters > n:
        raise ValueError(f"n_clusters ({n_clusters}) exceeds n ({n})")
    if max_iter <= 0:
        raise ValueError(f"max_iter must be positive, got {max_iter!r}")
    if not isinstance(n_init, int) or n_init < 1:
        raise ValueError(f"n_init must be a positive int, got {n_init!r}")
    rng = np.random.default_rng(seed)
    best_centres, best_labels, best_inertia = None, None, np.inf
    for _ in range(n_init):
        centres, labels, inertia = _kmeans_once(X, n_clusters, max_iter,
                                                tol, rng)
        if inertia < best_inertia:
            best_centres, best_labels, best_inertia = centres, labels, inertia
    return best_centres, best_labels


def _kmeans_once(X, n_clusters, max_iter, tol, rng):
    """One Lloyd run from a k-means++ start; returns (centres, labels, inertia)."""
    n, d = X.shape
    centres = np.empty((n_clusters, d))
    centres[0] = X[rng.integers(n)]
    dist_sq = np.sum((X - centres[0]) ** 2, axis=1)
    for j in range(1, n_clusters):
        probs = dist_sq / dist_sq.sum()
        centres[j] = X[rng.choice(n, p=probs)]
        dist_sq = np.minimum(dist_sq, np.sum((X - centres[j]) ** 2, axis=1))
    labels = np.zeros(n, dtype=int)
    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None, :] - centres[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        new_centres = centres.copy()
        for j in range(n_clusters):
            members = X[new_labels == j]
            if len(members):
                new_centres[j] = members.mean(axis=0)
            else:  # empty cluster: re-seed to a random point
                new_centres[j] = X[rng.integers(n)]
        shift = np.linalg.norm(new_centres - centres)
        centres, labels = new_centres, new_labels
        if shift < tol:
            break
    inertia = float(np.sum(np.min(
        np.linalg.norm(X[:, None, :] - centres[None, :, :], axis=2) ** 2,
        axis=1)))
    return centres, labels, inertia


def _pairwise_dists(A, B):
    return np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)


class RBFNetwork:
    """RBF network classifier with a ridge-regression readout.

    Parameters
    ----------
    n_centres : int
        Number of Gaussian hidden units (k-means centres).
    ridge : float
        Ridge penalty for the readout (must be >= 0).
    width_scale : float
        Multiplier on the data-driven Gaussian width.
    seed : int
        Seed for k-means initialisation.
    """

    def __init__(self, n_centres=12, ridge=1.0, width_scale=1.0, seed=0):
        if not isinstance(n_centres, int) or n_centres < 1:
            raise ValueError(f"n_centres must be a positive int, got {n_centres!r}")
        if ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {ridge!r}")
        if width_scale <= 0:
            raise ValueError(f"width_scale must be positive, got {width_scale!r}")
        self.n_centres = n_centres
        self.ridge = float(ridge)
        self.width_scale = float(width_scale)
        self.seed = seed
        self.centres_ = None
        self.widths_ = None
        self.coef_ = None
        self.classes_ = None

    def _activations(self, X):
        """Gaussian activations, shape (n, n_centres)."""
        dists = _pairwise_dists(X, self.centres_)
        return np.exp(-(dists ** 2) / (2.0 * self.widths_ ** 2))

    def fit(self, X, y):
        """Fit centres (k-means), widths, and the ridge readout."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y have different lengths: {X.shape[0]} vs {y.shape[0]}")
        if X.shape[0] < self.n_centres:
            raise ValueError(
                f"need at least n_centres ({self.n_centres}) samples, "
                f"got {X.shape[0]}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X contains NaN or inf")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("need at least 2 classes to classify")
        centres, _ = kmeans(X, self.n_centres, seed=self.seed)
        self.centres_ = centres
        # width per centre: mean distance to the other centres (if there
        # is only one centre, fall back to the data spread)
        if self.n_centres > 1:
            d = _pairwise_dists(centres, centres)
            np.fill_diagonal(d, np.inf)
            # per-centre width: distance to the nearest other centre
            self.widths_ = np.min(d, axis=1)
        else:
            self.widths_ = np.array([np.std(X)])
        self.widths_ = np.maximum(self.widths_ * self.width_scale, 1e-8)
        Phi = self._activations(X)
        Phi = np.column_stack([Phi, np.ones(X.shape[0])])  # bias term
        Y = np.zeros((X.shape[0], len(self.classes_)))
        for j, c in enumerate(self.classes_):
            Y[y == c, j] = 1.0
        A = Phi.T @ Phi + self.ridge * np.eye(Phi.shape[1])
        self.coef_ = np.linalg.solve(A, Phi.T @ Y)
        return self

    def decision_function(self, X):
        """Raw class scores, shape (n, n_classes)."""
        if self.coef_ is None:
            raise ValueError("model is not fitted yet; call fit() first")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.centres_.shape[1]:
            raise ValueError(
                f"expected X with {self.centres_.shape[1]} features, "
                f"got shape {X.shape}")
        Phi = self._activations(X)
        Phi = np.column_stack([Phi, np.ones(X.shape[0])])
        return Phi @ self.coef_

    def predict(self, X):
        """Predicted class labels."""
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def accuracy(self, X, y):
        """Fraction of correct predictions."""
        return float(np.mean(self.predict(X) == np.asarray(y)))


def make_blobs(n=300, centres=((0, 0), (4, 0), (2, 3.5)), std=0.8, seed=0):
    """Synthetic 2-D Gaussian blobs for classification.

    Returns (X, y): X shape (n, 2), y shape (n,) with one class per
    centre. Points are split evenly across centres (remainder goes to
    the first centres).
    """
    centres = np.asarray(centres, dtype=float)
    if centres.ndim != 2 or centres.shape[1] != 2:
        raise ValueError("centres must be a list of (x, y) pairs")
    if n <= 0:
        raise ValueError(f"n must be positive, got {n!r}")
    if std <= 0:
        raise ValueError(f"std must be positive, got {std!r}")
    rng = np.random.default_rng(seed)
    counts = [n // len(centres)] * len(centres)
    for i in range(n % len(centres)):
        counts[i] += 1
    parts, labels = [], []
    for j, (c, count) in enumerate(zip(centres, counts)):
        parts.append(rng.normal(c, std, size=(count, 2)))
        labels.append(np.full(count, j))
    X = np.vstack(parts)
    y = np.concatenate(labels)
    perm = rng.permutation(n)
    return X[perm], y[perm]
