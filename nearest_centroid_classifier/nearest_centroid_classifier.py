"""Nearest-centroid classifier with optional centroid shrinkage.

Each class is summarised by the mean of its training points (its
centroid); a new point gets the label of the closest centroid under
euclidean or manhattan distance.  With ``shrink_threshold`` set, every
centroid coordinate is soft-thresholded toward the overall data mean
(moved closer by that amount, never past it), which drops features
whose class means barely differ from the global mean and can improve
generalisation in high dimensions -- the idea behind shrunken-centroid
classification.  Probabilities come from a softmax over negative
distances, so closer centroids get exponentially more weight.
"""
import numpy as np


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


class NearestCentroidClassifier:
    """Classify by distance to (optionally shrunken) class centroids.

    Parameters
    ----------
    metric : 'euclidean' or 'manhattan'
    shrink_threshold : float or None
        Soft-threshold amount toward the overall mean, in feature
        units.  ``None`` or 0 disables shrinkage.
    temperature : float
        Softmax temperature for ``predict_proba`` (> 0); smaller values
        make probabilities sharper.

    Attributes
    ----------
    classes_, centroids_ (after shrinkage), raw_centroids_,
    overall_mean_, n_features_in_
    """

    def __init__(self, metric="euclidean", shrink_threshold=None,
                 temperature=1.0):
        if metric not in ("euclidean", "manhattan"):
            raise ValueError(
                f"metric must be 'euclidean' or 'manhattan', got {metric!r}")
        if shrink_threshold is not None and shrink_threshold < 0:
            raise ValueError("shrink_threshold must be >= 0 or None")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.metric = metric
        self.shrink_threshold = shrink_threshold
        self.temperature = float(temperature)

    def fit(self, X, y):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("y must contain at least two classes")
        self.n_features_in_ = X.shape[1]
        self.overall_mean_ = X.mean(axis=0)
        self.raw_centroids_ = np.array(
            [X[y == c].mean(axis=0) for c in self.classes_])
        if self.shrink_threshold:
            diff = self.raw_centroids_ - self.overall_mean_
            shrunk = np.sign(diff) * np.maximum(
                np.abs(diff) - self.shrink_threshold, 0.0)
            self.centroids_ = self.overall_mean_ + shrunk
        else:
            self.centroids_ = self.raw_centroids_.copy()
        return self

    def _check(self, X):
        if not hasattr(self, "centroids_"):
            raise ValueError(
                "NearestCentroidClassifier is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X

    def distances(self, X):
        """(n_samples, n_classes) distance to each class centroid."""
        X = self._check(X)
        diff = X[:, None, :] - self.centroids_[None, :, :]
        if self.metric == "euclidean":
            return np.sqrt(np.sum(diff ** 2, axis=2))
        return np.sum(np.abs(diff), axis=2)

    def predict(self, X):
        idx = np.argmin(self.distances(X), axis=1)
        return self.classes_[idx]

    def predict_proba(self, X):
        logits = -self.distances(X) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def score(self, X, y):
        y = np.asarray(y)
        pred = self.predict(X)
        if y.ndim != 1 or len(y) != len(pred):
            raise ValueError("y must be 1D with one label per row of X")
        return float(np.mean(pred == y))
