"""Classifier chain for multi-label classification.

Multi-label problems (tagging an article with several topics, several
diseases per patient) have correlated labels.  A classifier chain
exploits that: labels are predicted one at a time in a fixed order,
and each label's logistic regression receives the original features
*plus* the labels already decided earlier in the chain -- the true
labels during training, the model's own predictions at test time.
This lets later labels use label correlations that independent
per-label classifiers (binary relevance) cannot see.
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


def _validate_Y(Y, n):
    Y = np.asarray(Y, dtype=float)
    if Y.ndim != 2 or Y.shape[0] != n or Y.shape[1] < 2:
        raise ValueError(
            f"Y must be 2D with one row per sample and >= 2 labels, "
            f"got shape {Y.shape}")
    if not np.all(np.isin(Y, [0.0, 1.0])):
        raise ValueError("Y must be binary (only 0/1 values)")
    return Y


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _fit_logistic(X, y, alpha, max_iter=100):
    """L2-penalised logistic regression by IRLS (Newton steps)."""
    n, p = X.shape
    design = np.column_stack([np.ones(n), X])
    if y.min() == y.max():  # single class: constant model
        prob = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        beta = np.zeros(p + 1)
        beta[0] = np.log(prob / (1 - prob))
        return beta
    penalty = np.eye(p + 1) * alpha
    penalty[0, 0] = 0.0
    beta = np.zeros(p + 1)
    for _ in range(max_iter):
        prob = _sigmoid(design @ beta)
        w = np.maximum(prob * (1 - prob), 1e-9)
        grad = design.T @ (prob - y) + penalty @ beta
        hess = (design * w[:, None]).T @ design + penalty
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


class ClassifierChain:
    """Chain of logistic regressions over correlated binary labels.

    Parameters
    ----------
    order : array-like of int or None
        Order in which labels are predicted; must be a permutation of
        ``range(n_labels)``.  Defaults to the natural column order.
    alpha : float
        L2 penalty strength for each logistic regression (> 0 keeps
        IRLS stable on separable data).

    Attributes
    ----------
    order_ : the label order used.  n_labels_ : number of labels.
    coefs_ : list of weight vectors (intercept first), one per chain
        step, each one longer than the previous as labels are appended.
    """

    def __init__(self, order=None, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        self.order = order
        self.alpha = float(alpha)

    def fit(self, X, Y):
        X = _validate_X(X)
        Y = _validate_Y(Y, len(X))
        self.n_features_in_ = X.shape[1]
        self.n_labels_ = Y.shape[1]
        if self.order is None:
            order = np.arange(self.n_labels_)
        else:
            order = np.asarray(self.order, dtype=int)
            if sorted(order.tolist()) != list(range(self.n_labels_)):
                raise ValueError(
                    "order must be a permutation of range(n_labels)")
        self.order_ = order
        self.coefs_ = []
        augmented = X
        for label in order:
            beta = _fit_logistic(augmented, Y[:, label], self.alpha)
            self.coefs_.append(beta)
            augmented = np.column_stack([augmented, Y[:, label]])
        return self

    def predict_proba(self, X):
        """(n_samples, n_labels) probability that each label is 1.

        Earlier labels enter later models as their hard 0/1 predictions
        (threshold 0.5), matching how the chain was trained.
        """
        if not hasattr(self, "coefs_"):
            raise ValueError("ClassifierChain is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        proba = np.zeros((len(X), self.n_labels_))
        augmented = X
        for beta, label in zip(self.coefs_, self.order_):
            design = np.column_stack([np.ones(len(X)), augmented])
            prob = _sigmoid(design @ beta)
            proba[:, label] = prob
            augmented = np.column_stack([augmented, (prob >= 0.5).astype(float)])
        return proba

    def predict(self, X):
        """(n_samples, n_labels) 0/1 label predictions."""
        return (self.predict_proba(X) >= 0.5).astype(int)

    def score(self, X, Y):
        """Subset accuracy: fraction of rows with every label correct."""
        Y = _validate_Y(Y, len(np.asarray(X)))
        if Y.shape[1] != self.n_labels_:
            raise ValueError(
                f"Y has {Y.shape[1]} labels, expected {self.n_labels_}")
        return float(np.mean(np.all(self.predict(X) == Y, axis=1)))

    def hamming_loss(self, X, Y):
        """Fraction of individual label predictions that are wrong."""
        Y = _validate_Y(Y, len(np.asarray(X)))
        if Y.shape[1] != self.n_labels_:
            raise ValueError(
                f"Y has {Y.shape[1]} labels, expected {self.n_labels_}")
        return float(np.mean(self.predict(X) != Y))
