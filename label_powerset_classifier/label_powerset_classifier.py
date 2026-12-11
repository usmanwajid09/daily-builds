"""Label powerset classifier for multi-label classification.

Instead of predicting each label separately, label powerset treats
every distinct *combination* of labels seen in training as one class
of a single multi-class problem, solved here with softmax (multinomial
logistic) regression trained by full-batch gradient descent on
standardised features.  It captures label correlations exactly --
predictions are always combinations that actually occur -- at the cost
of being unable to output a combination never seen in training, and of
the class count growing with the number of distinct combinations.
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


class LabelPowersetClassifier:
    """Softmax regression over unique label combinations.

    Parameters
    ----------
    alpha : float
        L2 penalty strength on the weights (not the intercepts).
    lr : float
        Gradient-descent learning rate (features are standardised
        internally, so the default works on typical scales).
    max_iter : int
        Gradient-descent iterations.

    Attributes
    ----------
    classes_ : (n_combinations, n_labels) unique label combinations,
        sorted lexicographically; row k is combination class k.
    coef_ : (n_combinations, n_features) weights on standardised X.
    intercept_ : (n_combinations,) intercepts.
    n_labels_ : number of labels.
    """

    def __init__(self, alpha=1e-3, lr=0.5, max_iter=1000):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if lr <= 0:
            raise ValueError("lr must be > 0")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        self.alpha = float(alpha)
        self.lr = float(lr)
        self.max_iter = int(max_iter)

    def fit(self, X, Y):
        X = _validate_X(X)
        Y = _validate_Y(Y, len(X))
        n, p = X.shape
        self.n_features_in_ = p
        self.n_labels_ = Y.shape[1]
        self.classes_, class_idx = np.unique(Y.astype(int), axis=0,
                                              return_inverse=True)
        class_idx = class_idx.ravel()
        k = len(self.classes_)
        self.x_mean_ = X.mean(axis=0)
        self.x_scale_ = X.std(axis=0)
        self.x_scale_[self.x_scale_ == 0] = 1.0
        Xs = (X - self.x_mean_) / self.x_scale_
        design = np.column_stack([np.ones(n), Xs])
        targets = np.zeros((n, k))
        targets[np.arange(n), class_idx] = 1.0
        W = np.zeros((p + 1, k))
        if k > 1:
            for _ in range(self.max_iter):
                logits = design @ W
                logits -= logits.max(axis=1, keepdims=True)
                exp = np.exp(logits)
                proba = exp / exp.sum(axis=1, keepdims=True)
                grad = design.T @ (proba - targets) / n
                grad[1:] += self.alpha * W[1:]
                W -= self.lr * grad
        self.intercept_ = W[0]
        self.coef_ = W[1:].T
        return self

    def predict_proba(self, X):
        """(n_samples, n_combinations) probability per combination."""
        if not hasattr(self, "coef_"):
            raise ValueError(
                "LabelPowersetClassifier is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        Xs = (X - self.x_mean_) / self.x_scale_
        logits = Xs @ self.coef_.T + self.intercept_
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X):
        """(n_samples, n_labels) 0/1 predictions (a seen combination)."""
        proba = self.predict_proba(X)  # raises if not fitted
        return self.classes_[np.argmax(proba, axis=1)]

    def label_proba(self, X):
        """(n_samples, n_labels) marginal probability each label is 1."""
        return self.predict_proba(X) @ self.classes_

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
