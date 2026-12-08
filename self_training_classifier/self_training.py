"""Self-training: semi-supervised learning by confident pseudo-labelling.

Train a base classifier on the few labelled points, predict probabilities
on the unlabelled pool, add every point whose confidence is at least
``threshold`` to the training set with its predicted label, and repeat
until nothing new passes the threshold or ``max_iter`` is reached.

Base estimators: ``"centroid"`` (nearest class centroid, probabilities
from a softmax over negative squared distances) and ``"logistic"``
(one-vs-rest logistic regression by gradient descent). Features are
standardised using all points passed to fit (labelled + unlabelled).

Usage: ``fit(X, y)`` with ``y == -1`` for unlabelled rows, or
``fit(X_labelled, y_labelled, X_unlabelled=...)``.
"""
import numpy as np


def _validate_X(X, name="X"):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} must contain only finite values")
    return X


class _CentroidBase:
    def fit(self, X, y, classes):
        self.centroids_ = np.vstack([X[y == c].mean(axis=0) for c in classes])
        # Temperature: mean within-class squared distance (floor for safety).
        d2 = np.array([np.mean(np.sum((X[y == c] - self.centroids_[i]) ** 2, axis=1))
                       for i, c in enumerate(classes)])
        self.temperature_ = max(float(np.mean(d2)), 1e-6)
        return self

    def predict_proba(self, X):
        d2 = np.sum((X[:, None, :] - self.centroids_[None]) ** 2, axis=2)
        logits = -d2 / self.temperature_
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)


class _LogisticBase:
    def fit(self, X, y, classes, epochs=400, lr=0.5):
        W = np.zeros((len(classes), X.shape[1])); b = np.zeros(len(classes))
        Y = np.column_stack([(y == c).astype(float) for c in classes])
        for _ in range(epochs):
            z = X @ W.T + b
            p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
            g = (p - Y) / len(X)
            W -= lr * (g.T @ X + 1e-4 * W); b -= lr * g.sum(axis=0)
        self.W_, self.b_ = W, b
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-np.clip(X @ self.W_.T + self.b_, -30, 30)))
        return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)


class SelfTrainingClassifier:
    def __init__(self, base="centroid", threshold=0.85, max_iter=20):
        if base not in ("centroid", "logistic"):
            raise ValueError("base must be 'centroid' or 'logistic'")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        self.base, self.threshold, self.max_iter = base, float(threshold), int(max_iter)

    def _new_base(self):
        return _CentroidBase() if self.base == "centroid" else _LogisticBase()

    def fit(self, X, y, X_unlabelled=None):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        if X_unlabelled is not None:
            Xu = _validate_X(X_unlabelled, "X_unlabelled")
            if Xu.shape[1] != X.shape[1]:
                raise ValueError("X_unlabelled must have the same number of features as X")
            if np.any(y == -1):
                raise ValueError("pass unlabelled data either as y == -1 or X_unlabelled, not both")
            X_all = np.vstack([X, Xu]); y_all = np.concatenate([y, np.full(len(Xu), -1, dtype=object)])
            labelled = np.zeros(len(X_all), dtype=bool); labelled[:len(X)] = True
        else:
            X_all, y_all = X, y.astype(object)
            labelled = y != -1
        if labelled.sum() == 0:
            raise ValueError("at least some labelled examples are required (y != -1)")
        classes = np.unique(y_all[labelled])
        if len(classes) < 2:
            raise ValueError("labelled data must contain at least 2 classes")
        for c in classes:
            if np.sum(y_all[labelled] == c) < 1:
                raise ValueError(f"class {c!r} has no labelled examples")
        self.classes_, self.n_features_in_ = classes, X.shape[1]
        self.mean_ = X_all.mean(axis=0)
        self.scale_ = X_all.std(axis=0); self.scale_[self.scale_ == 0] = 1.0
        Xs = (X_all - self.mean_) / self.scale_
        train_mask = labelled.copy()
        y_train = y_all.copy()
        self.pseudo_label_counts_ = []
        self.n_labelled_ = int(labelled.sum())
        for _ in range(self.max_iter):
            self.base_ = self._new_base().fit(Xs[train_mask], y_train[train_mask], classes)
            remaining = ~train_mask
            if not remaining.any():
                break
            proba = self.base_.predict_proba(Xs[remaining])
            conf, pred_idx = proba.max(axis=1), proba.argmax(axis=1)
            accept_local = conf >= self.threshold
            if not accept_local.any():
                break
            rem_idx = np.flatnonzero(remaining)[accept_local]
            y_train[rem_idx] = classes[pred_idx[accept_local]]
            train_mask[rem_idx] = True
            self.pseudo_label_counts_.append(int(len(rem_idx)))
        # Final refit on everything accepted (also covers no-accept case).
        self.base_ = self._new_base().fit(Xs[train_mask], y_train[train_mask], classes)
        self.n_iter_ = len(self.pseudo_label_counts_)
        self.final_training_size_ = int(train_mask.sum())
        self.n_pseudo_labelled_ = self.final_training_size_ - self.n_labelled_
        return self

    def predict_proba(self, X):
        if not hasattr(self, "base_"):
            raise ValueError("SelfTrainingClassifier is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return self.base_.predict_proba((X - self.mean_) / self.scale_)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X, y):
        y = np.asarray(y)
        if len(y) == 0:
            raise ValueError("y must not be empty")
        return float(np.mean(self.predict(X) == y))
