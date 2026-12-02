"""Categorical naive Bayes classifier for discrete features, numpy only."""

import numpy as np


class CategoricalNB:
    """Categorical Naive Bayes for discrete/categorical features.

    Each feature is assumed to take a small number of integer categories
    (0, 1, ..., n_categories - 1). Class-conditional feature probabilities
    are estimated with Laplace (additive) smoothing.

    Parameters
    ----------
    alpha : float, default=1.0
        Additive (Laplace) smoothing parameter. Must be >= 0.
    fit_prior : bool, default=True
        Whether to learn class prior probabilities from the data. If False,
        a uniform prior is used.
    n_categories : int or list of int, optional
        Number of categories per feature. If None, it is inferred from the
        training data (max value + 1 per feature).

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Unique class labels seen during fitting.
    class_log_prior_ : ndarray of shape (n_classes,)
        Log prior probability of each class.
    feature_log_prob_ : list of ndarray
        Log probability of each category per feature per class.
        ``feature_log_prob_[j]`` has shape (n_classes, n_categories_j).
    n_categories_ : ndarray of shape (n_features,)
        Number of categories per feature.
    """

    def __init__(self, alpha=1.0, fit_prior=True, n_categories=None):
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha!r}")
        if n_categories is not None:
            cats = np.atleast_1d(np.asarray(n_categories))
            if cats.ndim != 1 or np.any(cats <= 0):
                raise ValueError(
                    "n_categories must be a positive int or a list of "
                    f"positive ints, got {n_categories!r}"
                )
        self.alpha = float(alpha)
        self.fit_prior = bool(fit_prior)
        self.n_categories = n_categories

    def _validate_X(self, X, training=False):
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"X must be a 2D array, got shape {X.shape}")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must not be empty")
        if not np.issubdtype(X.dtype, np.integer):
            if not np.all(np.equal(np.mod(X, 1), 0)):
                raise ValueError("X must contain integer category values")
            X = X.astype(int)
        if np.any(X < 0):
            raise ValueError("Category values must be non-negative integers")
        if training:
            return X
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        return X

    def fit(self, X, y):
        """Fit the classifier to categorical training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Integer category values, one column per feature.
        y : array-like of shape (n_samples,)
            Class labels.

        Returns
        -------
        self
        """
        X = self._validate_X(X, training=True)
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        if y.shape[0] != X.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} samples but y has {y.shape[0]}"
            )
        if y.shape[0] == 0:
            raise ValueError("y must not be empty")

        self.n_features_in_ = X.shape[1]
        self.classes_, class_count = np.unique(y, return_counts=True)
        n_classes = len(self.classes_)
        self.class_count_ = class_count.astype(float)

        if self.n_categories is None:
            self.n_categories_ = X.max(axis=0) + 1
        else:
            cats = np.atleast_1d(np.asarray(self.n_categories, dtype=int))
            if cats.size == 1:
                self.n_categories_ = np.full(self.n_features_in_, cats[0])
            elif cats.size == self.n_features_in_:
                self.n_categories_ = cats
            else:
                raise ValueError(
                    "n_categories must have one entry per feature "
                    f"({self.n_features_in_}), got {cats.size}"
                )
        if np.any(X >= self.n_categories_):
            bad = np.where(np.any(X >= self.n_categories_, axis=1))[0][0]
            raise ValueError(
                f"Category value {X[bad].max()} at row {bad} exceeds "
                f"n_categories {self.n_categories_}"
            )

        if self.fit_prior:
            self.class_log_prior_ = np.log(class_count / class_count.sum())
        else:
            self.class_log_prior_ = np.full(
                n_classes, -np.log(n_classes)
            )

        self.feature_count_ = []
        self.feature_log_prob_ = []
        for j in range(self.n_features_in_):
            n_cat = int(self.n_categories_[j])
            counts = np.zeros((n_classes, n_cat), dtype=float)
            for c_idx, c in enumerate(self.classes_):
                col = X[y == c, j]
                vals, val_counts = np.unique(col, return_counts=True)
                counts[c_idx, vals] = val_counts
            smoothed = counts + self.alpha
            log_prob = np.log(smoothed / smoothed.sum(axis=1, keepdims=True))
            self.feature_count_.append(counts)
            self.feature_log_prob_.append(log_prob)
        return self

    def _joint_log_likelihood(self, X):
        X = self._validate_X(X)
        n_samples = X.shape[0]
        jll = np.tile(self.class_log_prior_, (n_samples, 1)).astype(float)
        for j in range(self.n_features_in_):
            col = X[:, j]
            n_cat = int(self.n_categories_[j])
            in_range = col < n_cat
            # Unseen categories get the smoothed (alpha-only) probability.
            log_prob = self.feature_log_prob_[j]
            unseen = np.log(self.alpha) - np.log(
                self.class_count_ + self.alpha * n_cat
            )
            jll += np.where(
                in_range[:, None],
                log_prob[:, col.clip(max=n_cat - 1)].T,
                unseen[None, :],
            )
        return jll

    def predict(self, X):
        """Predict class labels for X."""
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]

    def predict_proba(self, X):
        """Predict class probabilities for X (rows sum to 1)."""
        jll = self._joint_log_likelihood(X)
        shifted = jll - jll.max(axis=1, keepdims=True)
        proba = np.exp(shifted)
        return proba / proba.sum(axis=1, keepdims=True)

    def score(self, X, y):
        """Return mean classification accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))
