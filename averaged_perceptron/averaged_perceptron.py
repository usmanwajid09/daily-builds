"""Averaged perceptron classifier, from scratch (numpy only).

The plain perceptron keeps only its final weight vector, which depends
heavily on the last few (possibly noisy) examples seen.  The averaged
perceptron (Freund & Schapire) instead returns the average of the
weight vector over every training step, which is far more stable and
behaves much like an SVM on separable data.  This implementation is
the multiclass perceptron: one weight vector per class, predict the
highest score, and on a mistake add the example to the true class's
weights and subtract it from the predicted class's.  Binary problems
are just the two-class case.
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


class AveragedPerceptron:
    """Multiclass averaged perceptron.

    Parameters
    ----------
    eta0 : float, learning rate (constant).
    max_iter : int, number of passes (epochs) over the data.
    shuffle : bool, shuffle sample order each epoch.
    random_state : int or None, seed for shuffling.
    fit_intercept : bool, learn a per-class bias term.

    Attributes
    ----------
    coef_ : (n_classes, n_features) averaged weights used to predict.
    intercept_ : (n_classes,) averaged biases.
    margin_ : smallest training margin (true-class score minus best
        other score) under the averaged weights; positive means the
        averaged model separates the training set.
    n_updates_ : total number of mistake-driven updates.
    """

    def __init__(self, eta0=1.0, max_iter=50, shuffle=True,
                 random_state=None, fit_intercept=True):
        if eta0 <= 0:
            raise ValueError("eta0 must be positive")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        self.eta0 = float(eta0)
        self.max_iter = int(max_iter)
        self.shuffle = shuffle
        self.random_state = random_state
        self.fit_intercept = fit_intercept

    def fit(self, X, y):
        X = _check_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(
                f"y must be 1D with {X.shape[0]} entries, got shape {y.shape}")
        classes, y_idx = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("need at least 2 classes to train a perceptron")
        n, d = X.shape
        C = len(classes)
        W = np.zeros((C, d))
        b = np.zeros(C)
        W_sum = np.zeros_like(W)   # running sum for the average
        b_sum = np.zeros_like(b)
        steps = 0
        updates = 0
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.max_iter):
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            for i in order:
                scores = W @ X[i] + b
                pred = int(np.argmax(scores))
                if pred != y_idx[i]:
                    W[y_idx[i]] += self.eta0 * X[i]
                    W[pred] -= self.eta0 * X[i]
                    if self.fit_intercept:
                        b[y_idx[i]] += self.eta0
                        b[pred] -= self.eta0
                    updates += 1
                # Average over every step, mistake or not.
                W_sum += W
                b_sum += b
                steps += 1
        self.classes_ = classes
        self.coef_ = W_sum / steps
        self.intercept_ = b_sum / steps
        self.n_features_in_ = d
        self.n_updates_ = updates
        self.n_iter_ = self.max_iter
        self.margin_ = float(self.margins(X, y).min())
        return self

    def _check_fitted(self):
        if not hasattr(self, "coef_"):
            raise RuntimeError(
                "AveragedPerceptron is not fitted yet; call fit first")

    def decision_function(self, X):
        """Per-class scores X @ coef_.T + intercept_, shape (n, C)."""
        self._check_fitted()
        X = _check_X(X, self.n_features_in_)
        return X @ self.coef_.T + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)  # raises if not fitted
        return self.classes_[np.argmax(scores, axis=1)]

    def margins(self, X, y):
        """Per-sample margin: true-class score minus best other score.

        Positive exactly when the sample is classified correctly; the
        magnitude says by how much.
        """
        y = np.asarray(y)
        scores = self.decision_function(X)
        if y.shape[0] != scores.shape[0]:
            raise ValueError(
                f"y has {y.shape[0]} entries, X has {scores.shape[0]} rows")
        pos = {c: i for i, c in enumerate(self.classes_)}
        try:
            y_idx = np.array([pos[v] for v in y])
        except KeyError as exc:
            raise ValueError(f"unknown label {exc.args[0]!r}") from None
        true_scores = scores[np.arange(len(y)), y_idx]
        masked = scores.copy()
        masked[np.arange(len(y)), y_idx] = -np.inf
        return true_scores - masked.max(axis=1)

    def score(self, X, y):
        """Mean accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))
