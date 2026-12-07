"""Gaussian Naive Bayes classifier, from scratch (numpy only).

Each class is modelled as a product of independent Gaussians, one per
feature, estimated by the class-conditional mean and variance.  A small
variance-smoothing term (``var_smoothing`` times the largest feature
variance in the whole training set, as in scikit-learn) is added to
every variance so constant-within-a-class features do not produce
division by zero.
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


class GaussianNB:
    """Gaussian Naive Bayes.

    Parameters
    ----------
    priors : array-like of shape (n_classes,), optional
        Prior probability of each class (in sorted class order).  Must
        be non-negative and sum to 1.  Defaults to class frequencies.
    var_smoothing : float, default=1e-9
        Portion of the largest feature variance added to every
        class-conditional variance for numerical stability.
    """

    def __init__(self, priors=None, var_smoothing=1e-9):
        if var_smoothing < 0:
            raise ValueError("var_smoothing must be non-negative")
        self.priors = priors
        self.var_smoothing = float(var_smoothing)

    def fit(self, X, y):
        X = _check_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(
                f"y must be 1D with {X.shape[0]} entries, got shape {y.shape}")
        classes, counts = np.unique(y, return_counts=True)
        if self.priors is not None:
            priors = np.asarray(self.priors, dtype=float)
            if priors.shape != (len(classes),):
                raise ValueError(
                    f"priors must have {len(classes)} entries, "
                    f"got shape {priors.shape}")
            if np.any(priors < 0) or not np.all(np.isfinite(priors)):
                raise ValueError("priors must be finite and non-negative")
            if not np.isclose(priors.sum(), 1.0):
                raise ValueError(
                    f"priors must sum to 1, got {priors.sum():.6f}")
            self.class_prior_ = priors
        else:
            self.class_prior_ = counts / counts.sum()
        self.classes_ = classes
        self.class_count_ = counts.astype(float)
        self.n_features_in_ = X.shape[1]
        # Smoothing floor, scaled to the data (sklearn convention).
        self.epsilon_ = self.var_smoothing * np.var(X, axis=0).max()
        theta = np.empty((len(classes), X.shape[1]))
        var = np.empty_like(theta)
        for i, c in enumerate(classes):
            X_c = X[y == c]
            theta[i] = X_c.mean(axis=0)
            var[i] = X_c.var(axis=0)
        self.theta_ = theta
        self.var_ = var + self.epsilon_
        return self

    def _check_fitted(self):
        if not hasattr(self, "theta_"):
            raise RuntimeError("GaussianNB is not fitted yet; call fit first")

    def joint_log_likelihood(self, X):
        """Unnormalised log P(class) + log P(X | class), shape (n, C)."""
        self._check_fitted()
        X = _check_X(X, self.n_features_in_)
        # -0.5 * sum_j [ log(2*pi*var_cj) + (x_j - theta_cj)^2 / var_cj ]
        log_det = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_), axis=1)
        diff = X[:, None, :] - self.theta_[None, :, :]
        quad = -0.5 * np.sum(diff ** 2 / self.var_[None, :, :], axis=2)
        with np.errstate(divide="ignore"):
            log_prior = np.log(self.class_prior_)
        return log_prior[None, :] + log_det[None, :] + quad

    def predict_log_proba(self, X):
        """Log posterior probabilities, normalised per row (log-sum-exp)."""
        jll = self.joint_log_likelihood(X)
        m = jll.max(axis=1, keepdims=True)
        log_norm = m + np.log(np.sum(np.exp(jll - m), axis=1, keepdims=True))
        return jll - log_norm

    def predict_proba(self, X):
        """Posterior class probabilities; rows sum to 1."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        """Most probable class label for each sample."""
        jll = self.joint_log_likelihood(X)  # raises if not fitted
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X, y):
        """Mean accuracy on (X, y)."""
        y = np.asarray(y)
        return float(np.mean(self.predict(X) == y))
