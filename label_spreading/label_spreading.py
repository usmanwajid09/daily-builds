"""Label spreading (semi-supervised), from scratch (numpy only).

Label spreading (Zhou et al., 2004) propagates labels over a similarity
graph built from all points, labelled and unlabelled alike.  With W the
affinity matrix, D its degree diagonal, and S = D^{-1/2} W D^{-1/2} the
symmetrically normalised affinity (equivalently I minus the normalised
graph Laplacian), iterate

    F <- alpha * S @ F + (1 - alpha) * Y

where Y is the one-hot label matrix (zero rows for unlabelled points,
marked -1).  Unlike label *propagation*, which hard-clamps labelled
points back to their given labels every iteration, spreading only
soft-clamps them through the (1 - alpha) Y term, so a labelled point
surrounded by the other class can be overruled — useful when some
given labels are noisy.  ``alpha`` near 1 trusts the graph; near 0
trusts the given labels.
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


class LabelSpreading:
    """Semi-supervised label spreading over a similarity graph.

    Parameters
    ----------
    alpha : float in [0, 1), weight on graph propagation vs given labels.
    kernel : {"rbf", "knn", "precomputed"}
        Affinity construction.  "precomputed" means X passed to fit is
        already a square affinity matrix.
    gamma : float, RBF bandwidth: W_ij = exp(-gamma * ||x_i - x_j||^2).
    n_neighbors : int, neighbours kept per point for kernel="knn"
        (symmetrised by taking the max of W and W.T).
    max_iter, tol : iteration cap and convergence tolerance on F.

    Attributes
    ----------
    label_distributions_ : (n_samples, n_classes) rows summing to 1.
    transduction_ : predicted label for every training point.
    n_iter_ : iterations actually run.
    """

    def __init__(self, alpha=0.2, kernel="rbf", gamma=20.0, n_neighbors=7,
                 max_iter=200, tol=1e-4):
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must be in [0, 1)")
        if kernel not in ("rbf", "knn", "precomputed"):
            raise ValueError(
                f"kernel must be 'rbf', 'knn' or 'precomputed', got {kernel!r}")
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if tol < 0:
            raise ValueError("tol must be non-negative")
        self.alpha = float(alpha)
        self.kernel = kernel
        self.gamma = float(gamma)
        self.n_neighbors = int(n_neighbors)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _affinity(self, X):
        if self.kernel == "precomputed":
            W = np.asarray(X, dtype=float)
            if W.ndim != 2 or W.shape[0] != W.shape[1]:
                raise ValueError(
                    f"precomputed affinity must be square, got shape {W.shape}")
            if not np.all(np.isfinite(W)):
                raise ValueError("affinity matrix must contain only finite values")
            if np.any(W < 0):
                raise ValueError("affinity matrix must be non-negative")
            W = W.copy()
        else:
            X = _check_X(X)
            sq = (np.sum(X ** 2, axis=1)[:, None] - 2.0 * X @ X.T
                  + np.sum(X ** 2, axis=1)[None, :])
            W = np.exp(-self.gamma * np.maximum(sq, 0.0))
            if self.kernel == "knn":
                if self.n_neighbors >= X.shape[0]:
                    raise ValueError(
                        f"n_neighbors={self.n_neighbors} must be less than "
                        f"n_samples={X.shape[0]}")
                # Keep each point's n_neighbors strongest affinities.
                kth = np.partition(W, -self.n_neighbors - 1, axis=1)
                thresh = kth[:, -self.n_neighbors - 1][:, None]
                W = np.where(W > thresh, W, 0.0)
                W = np.maximum(W, W.T)  # symmetrise (union of edges)
        np.fill_diagonal(W, 0.0)
        return W

    def fit(self, X, y):
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        W = self._affinity(X)
        n = W.shape[0]
        if y.shape[0] != n:
            raise ValueError(f"y has {y.shape[0]} entries, X has {n} samples")
        labelled = y != -1
        if not np.any(labelled):
            raise ValueError("need at least one labelled sample (y != -1)")
        classes = np.unique(y[labelled])
        if len(classes) < 2:
            raise ValueError("need labelled samples from at least 2 classes")
        Y = np.zeros((n, len(classes)))
        pos = {c: i for i, c in enumerate(classes)}
        for i in np.where(labelled)[0]:
            Y[i, pos[y[i]]] = 1.0
        # Symmetric normalisation S = D^{-1/2} W D^{-1/2}; isolated
        # points (degree 0) get a zero row and keep only the Y term.
        degree = W.sum(axis=1)
        d_inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(np.maximum(degree, 1e-300)), 0.0)
        S = W * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
        F = Y.copy()
        for it in range(1, self.max_iter + 1):
            F_new = self.alpha * (S @ F) + (1.0 - self.alpha) * Y
            if np.abs(F_new - F).max() < self.tol:
                F = F_new
                break
            F = F_new
        self.classes_ = classes
        self.n_iter_ = it
        row_sums = F.sum(axis=1, keepdims=True)
        # Rows that stayed all-zero (isolated unlabelled) -> uniform.
        uniform = np.full_like(F, 1.0 / len(classes))
        self.label_distributions_ = np.where(
            row_sums > 0, F / np.maximum(row_sums, 1e-300), uniform)
        self.transduction_ = classes[np.argmax(F, axis=1)]
        return self

    def fit_predict(self, X, y):
        """Fit and return the transduced label for every point."""
        return self.fit(X, y).transduction_
