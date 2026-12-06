"""A single-level decision tree (decision stump), from scratch.

A stump makes exactly one split on one feature: every sample goes
left (``x[feature] <= threshold``) or right, and each side predicts
its majority class. The split is the one that minimises the weighted
impurity of the two sides, measured by Gini impurity or entropy.

A stump on its own is a weak learner — barely better than chance on
most problems — which is exactly what makes it useful: boosting
algorithms such as AdaBoost combine many stumps, each one fixing the
mistakes of the previous ones, into a strong classifier.
"""

import numpy as np


class DecisionStump:
    """One-split decision tree, chosen by Gini impurity or entropy.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default "gini"
        Impurity measure used to pick the best split.

    Attributes (set by :meth:`fit`)
    --------------------------------
    feature_index_ : int or None
        Index of the feature the stump splits on (``None`` when no
        valid split exists).
    threshold_ : float or None
        Split threshold; samples with ``x[feature] <= threshold``
        go left, the rest go right.
    left_class_, right_class_ : label
        Majority class on each side of the split.
    impurity_ : float
        Weighted impurity of the chosen split.
    classes_ : ndarray
        Sorted unique class labels seen in ``fit``.
    """

    def __init__(self, criterion="gini"):
        if criterion not in ("gini", "entropy"):
            raise ValueError(
                f"criterion must be 'gini' or 'entropy', got {criterion!r}"
            )
        self.criterion = criterion
        self.feature_index_ = None
        self.threshold_ = None
        self.left_class_ = None
        self.right_class_ = None
        self.impurity_ = None
        self.classes_ = None
        self._left_proba_ = None
        self._right_proba_ = None

    def _class_proportions(self, y_side):
        """Fraction of each class in ``y_side`` (aligned with classes_)."""
        counts = np.array([np.sum(y_side == c) for c in self.classes_],
                          dtype=float)
        if counts.sum() == 0:
            return np.zeros(len(self.classes_))
        return counts / counts.sum()

    # -- impurity helpers -------------------------------------------------

    def _impurity(self, y_side):
        """Gini or entropy impurity of one side's labels."""
        if len(y_side) == 0:
            return 0.0
        _, counts = np.unique(y_side, return_counts=True)
        probs = counts / counts.sum()
        if self.criterion == "gini":
            return float(1.0 - np.sum(probs ** 2))
        return float(-np.sum(probs * np.log2(probs)))

    @staticmethod
    def _majority_class(y_side, classes):
        """Majority label; ties broken by the smallest class label."""
        counts = np.array([np.sum(y_side == c) for c in classes])
        return classes[int(np.argmax(counts))]

    # -- fitting ----------------------------------------------------------

    def fit(self, X, y):
        """Find the single split that minimises weighted impurity.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self
        """
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(
                f"X must be 2D, got {X.ndim}D array with shape {X.shape}"
            )
        if X.shape[0] < 2:
            raise ValueError(
                f"X must have at least 2 samples, got {X.shape[0]}"
            )
        if len(y) != X.shape[0]:
            raise ValueError(
                f"y length ({len(y)}) must match number of samples "
                f"in X ({X.shape[0]})"
            )
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError(
                f"y must have at least 2 classes, got {len(classes)} "
                f"({classes.tolist()})"
            )

        n_samples, n_features = X.shape
        self.classes_ = classes

        best_impurity = np.inf
        best = None  # (feature, threshold, left, right)
        for feature in range(n_features):
            values = np.unique(X[:, feature])
            if len(values) < 2:
                continue  # constant feature: no split possible
            thresholds = (values[:-1] + values[1:]) / 2.0
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                weighted = (
                    left_mask.sum() * self._impurity(y[left_mask])
                    + right_mask.sum() * self._impurity(y[right_mask])
                ) / n_samples
                # Strict "<" keeps the first (lowest feature, then
                # lowest threshold) split on ties.
                if weighted < best_impurity:
                    best_impurity = weighted
                    best = (
                        feature,
                        float(threshold),
                        self._majority_class(y[left_mask], classes),
                        self._majority_class(y[right_mask], classes),
                    )

        if best is None:
            # No feature yields a valid split (all constant): predict
            # the global majority class from both sides.
            majority = self._majority_class(y, classes)
            self.feature_index_ = None
            self.threshold_ = None
            self.left_class_ = majority
            self.right_class_ = majority
            self.impurity_ = self._impurity(y)
            self._left_proba_ = self._class_proportions(y)
            self._right_proba_ = self._class_proportions(y)
            return self

        self.feature_index_, self.threshold_, self.left_class_, \
            self.right_class_ = best
        self.impurity_ = float(best_impurity)
        left_mask = X[:, self.feature_index_] <= self.threshold_
        self._left_proba_ = self._class_proportions(y[left_mask])
        self._right_proba_ = self._class_proportions(y[~left_mask])
        return self

    # -- prediction -------------------------------------------------------

    def _check_fitted(self):
        if self.classes_ is None:
            raise RuntimeError(
                "DecisionStump is not fitted yet; call fit(X, y) first"
            )

    def _side(self, X):
        """Boolean mask of samples going left (True) vs right (False)."""
        self._check_fitted()
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(
                f"X must be 2D, got {X.ndim}D array with shape {X.shape}"
            )
        if self.feature_index_ is None:
            return np.ones(X.shape[0], dtype=bool)
        return X[:, self.feature_index_] <= self.threshold_

    def predict(self, X):
        """Predict the class label for each sample in X."""
        left = self._side(X)
        return np.where(left, self.left_class_, self.right_class_)

    def predict_proba(self, X):
        """Class proportions on the side each sample falls on.

        Rows sum to 1. The proportions come from the training data on
        each side of the split; with no valid split both sides use the
        global class proportions.
        """
        left = self._side(X)
        n = left.shape[0]
        proba = np.zeros((n, len(self.classes_)), dtype=float)
        proba[left] = self._left_proba_
        proba[~left] = self._right_proba_
        return proba

    def score(self, X, y):
        """Mean accuracy of :meth:`predict` on (X, y)."""
        y = np.asarray(y)
        return float(np.mean(self.predict(X) == y))
