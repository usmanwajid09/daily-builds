"""Logistic classifier trained with focal loss (Lin et al., 2017).

loss = -alpha_t * (1 - p_t)^gamma * log(p_t), where p_t is the predicted
probability of the true class. gamma=0 recovers (alpha-weighted) cross
entropy; larger gamma down-weights easy examples so training focuses on
hard / minority-class examples. Trained by full-batch gradient descent
with standardised features; multiclass via one-vs-rest.
"""
import numpy as np


def focal_loss(y_true, p, gamma=2.0, alpha=0.25):
    """Mean focal loss. y_true in {0,1}, p = P(y=1)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    if y.shape != p.shape:
        raise ValueError("y_true and p must have the same shape")
    if gamma < 0 or not 0.0 <= alpha <= 1.0:
        raise ValueError("gamma must be >= 0 and alpha in [0, 1]")
    p_t = np.where(y == 1, p, 1 - p)
    a_t = np.where(y == 1, alpha, 1 - alpha)
    return float(np.mean(-a_t * (1 - p_t) ** gamma * np.log(p_t)))


def _sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))),
                    np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def _grad_wrt_score(y, p, gamma, alpha):
    """d focal loss / d logit, per sample (before mean)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    pos = alpha * (1 - p) ** gamma * (gamma * p * np.log(p) - (1 - p))
    neg = (1 - alpha) * p ** gamma * (p - gamma * (1 - p) * np.log(1 - p))
    return np.where(y == 1, pos, neg)


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X must be a non-empty 2D array, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


class FocalLossClassifier:
    def __init__(self, gamma=2.0, alpha=0.25, learning_rate=0.5,
                 n_epochs=500, l2=1e-4):
        if gamma < 0:
            raise ValueError("gamma must be >= 0")
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if learning_rate <= 0 or int(n_epochs) < 1 or l2 < 0:
            raise ValueError("learning_rate > 0, n_epochs >= 1 and l2 >= 0 required")
        self.gamma, self.alpha = float(gamma), float(alpha)
        self.learning_rate, self.n_epochs, self.l2 = float(learning_rate), int(n_epochs), float(l2)

    def fit(self, X, y):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError("need at least 2 classes")
        self.classes_, self.n_features_in_ = classes, X.shape[1]
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0); self.scale_[self.scale_ == 0] = 1.0
        Xs = (X - self.mean_) / self.scale_
        targets = classes[1:] if len(classes) == 2 else classes
        W = np.zeros((len(targets), X.shape[1])); b = np.zeros(len(targets))
        self.loss_history_ = []
        for _ in range(self.n_epochs):
            total = 0.0
            for k, cls in enumerate(targets):
                yb = (y == cls).astype(float)
                p = _sigmoid(Xs @ W[k] + b[k])
                total += focal_loss(yb, p, self.gamma, self.alpha)
                g = _grad_wrt_score(yb, p, self.gamma, self.alpha) / len(X)
                W[k] -= self.learning_rate * (Xs.T @ g + self.l2 * W[k])
                b[k] -= self.learning_rate * g.sum()
            self.loss_history_.append(total / len(targets))
        self.coef_, self.intercept_, self.n_iter_ = W, b, self.n_epochs
        return self

    def predict_proba(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("FocalLossClassifier is not fitted yet; call fit(X, y) first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        p = _sigmoid(((X - self.mean_) / self.scale_) @ self.coef_.T + self.intercept_)
        if len(self.classes_) == 2:
            return np.column_stack([1 - p[:, 0], p[:, 0]])
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X, y):
        y = np.asarray(y)
        if len(y) == 0:
            raise ValueError("y must not be empty")
        return float(np.mean(self.predict(X) == y))
