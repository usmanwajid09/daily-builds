"""Multinomial Naive Bayes for non-negative count features.

The classic text-classification model: each class has a smoothed
multinomial distribution over features (word counts), estimated with
additive (Laplace/Lidstone) smoothing ``alpha``.  Prediction is done in
log space for numerical stability.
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
    if np.any(X < 0):
        raise ValueError("X must be non-negative counts for MultinomialNB")
    return X


class MultinomialNB:
    """Multinomial Naive Bayes classifier.

    Parameters
    ----------
    alpha : float
        Additive smoothing strength; must be > 0.
    fit_prior : bool
        Learn class priors from class frequencies; if False, use uniform.
    class_prior : array-like or None
        Explicit class priors (overrides ``fit_prior``); must be positive
        and sum to 1.

    Attributes
    ----------
    classes_ : sorted unique labels seen in fit.
    class_count_, feature_count_ : raw counts per class / class-feature.
    feature_log_prob_ : log P(feature | class), shape (n_classes, n_features).
    class_log_prior_ : log class priors.
    """

    def __init__(self, alpha=1.0, fit_prior=True, class_prior=None):
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        self.alpha = float(alpha)
        self.fit_prior = bool(fit_prior)
        self.class_prior = class_prior

    def fit(self, X, y):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        self.classes_ = np.unique(y)
        n_classes, n_features = len(self.classes_), X.shape[1]
        self.n_features_in_ = n_features
        self.class_count_ = np.zeros(n_classes)
        self.feature_count_ = np.zeros((n_classes, n_features))
        for i, cls in enumerate(self.classes_):
            mask = y == cls
            self.class_count_[i] = mask.sum()
            self.feature_count_[i] = X[mask].sum(axis=0)

        smoothed = self.feature_count_ + self.alpha
        self.feature_log_prob_ = np.log(
            smoothed / smoothed.sum(axis=1, keepdims=True))

        if self.class_prior is not None:
            prior = np.asarray(self.class_prior, dtype=float)
            if prior.shape != (n_classes,):
                raise ValueError(
                    f"class_prior must have {n_classes} entries, got shape {prior.shape}")
            if np.any(prior <= 0) or not np.all(np.isfinite(prior)):
                raise ValueError("class_prior entries must be positive and finite")
            if not np.isclose(prior.sum(), 1.0):
                raise ValueError("class_prior must sum to 1")
            self.class_log_prior_ = np.log(prior)
        elif self.fit_prior:
            self.class_log_prior_ = np.log(
                self.class_count_ / self.class_count_.sum())
        else:
            self.class_log_prior_ = np.full(n_classes, -np.log(n_classes))
        return self

    def _joint_log_likelihood(self, X):
        if not hasattr(self, "classes_"):
            raise ValueError("MultinomialNB is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict_log_proba(self, X):
        """Normalised log posterior per class, shape (n, n_classes)."""
        jll = self._joint_log_likelihood(X)
        log_norm = np.logaddexp.reduce(jll, axis=1, keepdims=True)
        return jll - log_norm

    def predict_proba(self, X):
        """Posterior probability per class; rows sum to 1."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        """Most probable class label per row."""
        jll = self._joint_log_likelihood(X)  # raises if not fitted
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X, y):
        """Classification accuracy."""
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(_validate_X(X)):
            raise ValueError("y must be 1D with one label per row of X")
        return float(np.mean(self.predict(X) == y))
