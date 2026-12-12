"""k-NN search and classification under the Minkowski distance.

The Minkowski distance ``(sum |a_i - b_i|^p)^(1/p)`` generalises the
familiar metrics: ``p = 1`` is manhattan, ``p = 2`` euclidean, and
``p = inf`` Chebyshev (largest single-coordinate difference).  Values
of ``p`` below 1 are rejected because they do not satisfy the
triangle inequality, so "nearest" stops behaving like a distance.
On top of exact brute-force search this provides k-nearest-neighbour
queries, radius queries (all points within a distance), and majority
/ distance-weighted k-NN classification.  Exact search is O(n) per
query -- fine for small-to-medium data and a correct baseline for
approximate indexes.
"""
import numpy as np


def _validate_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        raise ValueError("p must be >= 1 (or inf for Chebyshev)")
    if p < 1:
        raise ValueError(
            f"p must be >= 1 for a valid Minkowski distance, got {p}")
    return float(p)


def _validate_X(X, name="X"):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"{name} must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} must contain only finite values")
    return X


def minkowski_distance(a, b, p=2):
    """Minkowski distance between two 1D vectors (p >= 1 or inf)."""
    p = _validate_p(p)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("a and b must be non-empty 1D vectors of equal length")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("a and b must contain only finite values")
    diff = np.abs(a - b)
    if np.isinf(p):
        return float(diff.max())
    return float(np.sum(diff ** p) ** (1.0 / p))


class MinkowskiSearch:
    """Exact k-NN / radius search and k-NN classification, Minkowski p.

    Parameters
    ----------
    p : float  Minkowski exponent, >= 1 or inf (1=manhattan,
        2=euclidean, inf=Chebyshev).
    k : int    Default neighbours for classification (>= 1).
    weights : 'uniform' or 'distance'
        Vote weighting for ``predict`` / ``predict_proba``.

    Attributes
    ----------
    classes_ (when labels were given), n_samples_, n_features_in_
    """

    def __init__(self, p=2, k=5, weights="uniform"):
        self.p = _validate_p(p)
        if k < 1:
            raise ValueError("k must be >= 1")
        if weights not in ("uniform", "distance"):
            raise ValueError(
                f"weights must be 'uniform' or 'distance', got {weights!r}")
        self.k = int(k)
        self.weights = weights

    def fit(self, X, y=None):
        X = _validate_X(X)
        if self.k > len(X):
            raise ValueError(f"k={self.k} exceeds n_samples={len(X)}")
        self._X = X
        self.n_samples_, self.n_features_in_ = X.shape
        if y is None:
            self._y = None
            self.classes_ = None
        else:
            y = np.asarray(y)
            if y.ndim != 1 or len(y) != len(X):
                raise ValueError("y must be 1D with one label per row of X")
            self._y = y
            self.classes_ = np.unique(y)
            if len(self.classes_) < 2:
                raise ValueError("y must contain at least two classes")
        return self

    def _check_query(self, X):
        if not hasattr(self, "_X"):
            raise ValueError("MinkowskiSearch is not fitted yet; call fit first")
        X = _validate_X(X, name="query X")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"query X has {X.shape[1]} features, "
                f"expected {self.n_features_in_}")
        return X

    def _distances(self, X):
        diff = np.abs(X[:, None, :] - self._X[None, :, :])
        if np.isinf(self.p):
            return diff.max(axis=2)
        return np.sum(diff ** self.p, axis=2) ** (1.0 / self.p)

    def kneighbors(self, X, k=None):
        """Return (distances, indices) of the k nearest training points,
        each row sorted by increasing distance."""
        X = self._check_query(X)
        k = self.k if k is None else k
        if k < 1 or k > self.n_samples_:
            raise ValueError(
                f"k must lie in [1, {self.n_samples_}], got {k}")
        dists = self._distances(X)
        order = np.argsort(dists, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(dists, order, axis=1), order

    def radius_neighbors(self, X, radius):
        """All training points within ``radius`` of each query.

        Returns a list of (indices, distances) tuples, one per query,
        sorted by increasing distance; empty arrays when none qualify.
        """
        X = self._check_query(X)
        if radius < 0 or not np.isfinite(radius):
            raise ValueError("radius must be a finite value >= 0")
        dists = self._distances(X)
        results = []
        for row in dists:
            idx = np.where(row <= radius)[0]
            order = idx[np.argsort(row[idx], kind="stable")]
            results.append((order, row[order]))
        return results

    def _vote_proba(self, X):
        if not hasattr(self, "_X"):
            raise ValueError("MinkowskiSearch is not fitted yet; call fit first")
        if self._y is None:
            raise ValueError(
                "no labels were given to fit; classification unavailable")
        dists, idx = self.kneighbors(X)
        if self.weights == "distance":
            # Exact matches vote alone, as in standard k-NN.
            w = 1.0 / np.maximum(dists, 1e-300)
            exact = dists == 0
            has_exact = np.any(exact, axis=1)
            w[has_exact] = exact[has_exact].astype(float)
        else:
            w = np.ones_like(dists)
        proba = np.zeros((len(idx), len(self.classes_)))
        class_index = {c: i for i, c in enumerate(self.classes_)}
        for i in range(len(idx)):
            for j, train_i in enumerate(idx[i]):
                proba[i, class_index[self._y[train_i]]] += w[i, j]
        return proba / proba.sum(axis=1, keepdims=True)

    def predict_proba(self, X):
        return self._vote_proba(X)

    def predict(self, X):
        idx = np.argmax(self._vote_proba(X), axis=1)
        return self.classes_[idx]

    def score(self, X, y):
        y = np.asarray(y)
        pred = self.predict(X)
        if y.ndim != 1 or len(y) != len(pred):
            raise ValueError("y must be 1D with one label per row of X")
        return float(np.mean(pred == y))
