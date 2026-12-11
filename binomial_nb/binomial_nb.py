"""Binomial Naive Bayes for binary / count features.

Each feature ``j`` in class ``c`` is modelled as Binomial(N_j, p_cj):
the feature records how many of ``N_j`` trials "succeeded" (for plain
binary features N_j = 1, which is Bernoulli Naive Bayes).  Features are
assumed conditionally independent given the class, so the log joint is

    log P(c) + sum_j [ x_j log p_cj + (N_j - x_j) log(1 - p_cj) ]

(the binomial coefficient does not depend on the class and is dropped).
``p_cj`` is estimated with Laplace-style ``alpha`` smoothing, which also
keeps probabilities away from 0 and 1 so unseen patterns stay finite.
Useful for word-presence / word-count text classification, symptom
checklists, survey answers, and other count-of-trials data.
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
        raise ValueError("X counts must be non-negative")
    return X


class BinomialNB:
    """Binomial Naive Bayes classifier.

    Parameters
    ----------
    alpha : float
        Smoothing strength (> 0) for feature probabilities and priors.
    n_trials : int, array-like of int, or None
        Number of trials N_j per feature: a single int for all features
        or one value per feature.  ``None`` (default) infers N_j as the
        largest count seen for feature ``j`` in the training data
        (at least 1), which makes binary data behave as Bernoulli NB.

    Attributes
    ----------
    classes_ : sorted unique labels.
    feature_prob_ : (n_classes, n_features) estimated p_cj.
    class_log_prior_ : smoothed log class priors.
    n_trials_ : (n_features,) trials per feature actually used.
    """

    def __init__(self, alpha=1.0, n_trials=None):
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        self.alpha = float(alpha)
        self.n_trials = n_trials

    def fit(self, X, y):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        n, p = X.shape
        self.n_features_in_ = p
        if self.n_trials is None:
            trials = np.maximum(X.max(axis=0), 1.0)
        elif np.isscalar(self.n_trials):
            trials = np.full(p, float(self.n_trials))
        else:
            trials = np.asarray(self.n_trials, dtype=float)
            if trials.shape != (p,):
                raise ValueError(
                    f"n_trials must be a scalar or have one value per "
                    f"feature ({p}), got shape {trials.shape}")
        if np.any(trials < 1) or not np.all(np.isfinite(trials)):
            raise ValueError("n_trials values must be finite and >= 1")
        if np.any(X > trials):
            raise ValueError("X counts must not exceed n_trials per feature")
        self.n_trials_ = trials

        self.classes_, counts = np.unique(y, return_counts=True)
        if len(self.classes_) < 2:
            raise ValueError("y must contain at least two classes")
        self.class_log_prior_ = np.log(
            (counts + self.alpha) / (n + self.alpha * len(counts)))
        probs = []
        for c in self.classes_:
            Xc = X[y == c]
            successes = Xc.sum(axis=0)
            total_trials = len(Xc) * trials
            probs.append((successes + self.alpha)
                         / (total_trials + 2.0 * self.alpha))
        self.feature_prob_ = np.array(probs)
        return self

    def _check_fitted_X(self, X):
        if not hasattr(self, "feature_prob_"):
            raise ValueError("BinomialNB is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        if np.any(X > self.n_trials_):
            raise ValueError("X counts must not exceed n_trials per feature")
        return X

    def _joint_log_likelihood(self, X):
        log_p = np.log(self.feature_prob_)
        log_1mp = np.log1p(-self.feature_prob_)
        # x log p + (N - x) log(1-p) = x (log p - log(1-p)) + N log(1-p)
        return (X @ (log_p - log_1mp).T
                + (self.n_trials_ @ log_1mp.T)
                + self.class_log_prior_)

    def predict(self, X):
        X = self._check_fitted_X(X)
        return self.classes_[np.argmax(self._joint_log_likelihood(X), axis=1)]

    def predict_proba(self, X):
        X = self._check_fitted_X(X)
        jll = self._joint_log_likelihood(X)
        jll = jll - jll.max(axis=1, keepdims=True)
        exp = np.exp(jll)
        return exp / exp.sum(axis=1, keepdims=True)

    def score(self, X, y):
        y = np.asarray(y)
        pred = self.predict(X)
        if y.ndim != 1 or len(y) != len(pred):
            raise ValueError("y must be 1D with one label per row of X")
        return float(np.mean(pred == y))
