"""Radius-based neighbours classifier, from scratch with numpy only."""

import numpy as np


class RadiusNeighborsClassifier:
    """Classify a point by the training points within a fixed radius.

    Unlike k-NN, the neighbourhood size varies: a query point may have many
    neighbours, one, or none at all. Points with no neighbour inside the
    radius are given ``outlier_label`` (or the majority training class when
    ``outlier_label`` is None).

    Parameters
    ----------
    radius : float, default=1.0
        Radius of the neighbourhood. Must be > 0.
    weights : {"uniform", "distance"}, default="uniform"
        How neighbours vote: equal votes, or weighted by 1 / distance.
    outlier_label : int, optional
        Label given to points with no neighbour inside the radius. If None,
        the most frequent training class is used instead.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Unique class labels seen during fitting.
    """

    def __init__(self, radius=1.0, weights="uniform", outlier_label=None):
        if radius <= 0:
            raise ValueError(f"radius must be > 0, got {radius!r}")
        if weights not in ("uniform", "distance"):
            raise ValueError(
                f"weights must be 'uniform' or 'distance', got {weights!r}"
            )
        self.radius = float(radius)
        self.weights = weights
        self.outlier_label = outlier_label

    def fit(self, X, y):
        """Store the training set.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training points.
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X must be a 2D array, got shape {X.shape}")
        if X.shape[0] == 0:
            raise ValueError("X must not be empty")
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        if y.shape[0] != X.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} samples but y has {y.shape[0]}"
            )
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        self.X_train_ = X
        self.y_train_ = y
        self.n_features_in_ = X.shape[1]
        self.classes_, counts = np.unique(y, return_counts=True)
        self._majority_class = self.classes_[int(np.argmax(counts))]
        if self.outlier_label is not None and self.outlier_label not in self.classes_:
            raise ValueError(
                f"outlier_label {self.outlier_label!r} is not one of the "
                f"training classes {list(self.classes_)}"
            )
        return self

    def _neighbour_weights(self, X):
        """Return (distances, weights, in-radius mask) for each query point."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be a 2D array, got shape {X.shape}")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        diff = X[:, None, :] - self.X_train_[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))
        inside = dist <= self.radius
        if self.weights == "uniform":
            weights = inside.astype(float)
        else:
            weights = np.where(inside, 1.0 / (dist + 1e-8), 0.0)
        return dist, weights, inside

    def predict(self, X):
        """Predict class labels for X."""
        _, weights, inside = self._neighbour_weights(X)
        fallback = (
            self.outlier_label
            if self.outlier_label is not None
            else self._majority_class
        )
        preds = np.empty(len(weights), dtype=self.y_train_.dtype)
        for i, row in enumerate(weights):
            if not np.any(inside[i]):
                preds[i] = fallback
                continue
            votes = np.zeros(len(self.classes_), dtype=float)
            for c_idx, c in enumerate(self.classes_):
                votes[c_idx] = row[self.y_train_ == c].sum()
            preds[i] = self.classes_[int(np.argmax(votes))]
        return preds

    def predict_proba(self, X):
        """Predict class probabilities for X (rows sum to 1).

        Points with no neighbour inside the radius get a uniform
        distribution over the classes.
        """
        _, weights, inside = self._neighbour_weights(X)
        proba = np.zeros((len(weights), len(self.classes_)), dtype=float)
        for i, row in enumerate(weights):
            if not np.any(inside[i]):
                proba[i] = 1.0 / len(self.classes_)
                continue
            for c_idx, c in enumerate(self.classes_):
                proba[i, c_idx] = row[self.y_train_ == c].sum()
            proba[i] /= proba[i].sum()
        return proba

    def score(self, X, y):
        """Return mean classification accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))
