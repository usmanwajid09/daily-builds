"""Stochastic gradient descent classifier from scratch (numpy only).

Supports log loss (logistic regression) and hinge loss (linear SVM),
L2 regularisation, constant or inverse-scaling learning-rate schedules,
and mini-batch updates. Binary problems use a single weight vector;
multi-class problems use one-vs-rest.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class SGDClassifier:
    """SGD classifier with log-loss or hinge loss.

    Parameters
    ----------
    loss : {"log_loss", "hinge"}
        Loss function to minimise.
    penalty : {"l2", "none"}
        Regularisation applied to the weights (never to the intercept).
    alpha : float
        L2 strength; must be >= 0.
    eta0 : float
        Initial learning rate; must be > 0.
    learning_rate : {"constant", "invscaling"}
        Schedule: constant keeps ``eta0``; invscaling uses
        ``eta0 / (epoch + 1) ** power_t``.
    power_t : float
        Exponent for the invscaling schedule; must be > 0.
    n_epochs : int
        Passes over the training data in :meth:`fit`.
    batch_size : int
        Mini-batch size; must be >= 1.
    random_state : int or None
        Seed for shuffling each epoch.
    """

    def __init__(self, loss: str = "log_loss", penalty: str = "l2",
                 alpha: float = 0.0001, eta0: float = 0.1,
                 learning_rate: str = "invscaling", power_t: float = 0.5,
                 n_epochs: int = 20, batch_size: int = 32,
                 random_state: int | None = None):
        if loss not in ("log_loss", "hinge"):
            raise ValueError("loss must be 'log_loss' or 'hinge', got %r" % (loss,))
        if penalty not in ("l2", "none"):
            raise ValueError("penalty must be 'l2' or 'none', got %r" % (penalty,))
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
            raise TypeError("alpha must be a number")
        if float(alpha) < 0:
            raise ValueError("alpha must be >= 0, got %r" % (alpha,))
        if not isinstance(eta0, (int, float)) or isinstance(eta0, bool):
            raise TypeError("eta0 must be a number")
        if float(eta0) <= 0:
            raise ValueError("eta0 must be > 0, got %r" % (eta0,))
        if learning_rate not in ("constant", "invscaling"):
            raise ValueError(
                "learning_rate must be 'constant' or 'invscaling', got %r"
                % (learning_rate,))
        if not isinstance(power_t, (int, float)) or isinstance(power_t, bool):
            raise TypeError("power_t must be a number")
        if float(power_t) <= 0:
            raise ValueError("power_t must be > 0, got %r" % (power_t,))
        if not isinstance(n_epochs, int) or isinstance(n_epochs, bool):
            raise ValueError("n_epochs must be an integer")
        if n_epochs < 1:
            raise ValueError("n_epochs must be at least 1, got %r" % (n_epochs,))
        if not isinstance(batch_size, int) or isinstance(batch_size, bool):
            raise ValueError("batch_size must be an integer")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1, got %r" % (batch_size,))
        self.loss = loss
        self.penalty = penalty
        self.alpha = float(alpha)
        self.eta0 = float(eta0)
        self.learning_rate = learning_rate
        self.power_t = float(power_t)
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.classes_ = None
        self.coef_ = None
        self.intercept_ = None
        self.loss_ = None
        self.n_iter_ = 0

    # -- validation -----------------------------------------------------
    def _check_X_y(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional, got shape %s" % (X.shape,))
        if X.shape[0] < 2:
            raise ValueError("need at least 2 samples, got %d" % X.shape[0])
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError("y must be 1-dimensional, got shape %s" % (y.shape,))
        if len(y) != X.shape[0]:
            raise ValueError(
                "X and y have inconsistent lengths: %d vs %d"
                % (X.shape[0], len(y)))
        return X, y

    def _check_fitted(self):
        if self.classes_ is None:
            raise ValueError("model is not fitted yet; call fit first")

    def _eta(self, epoch: int) -> float:
        if self.learning_rate == "constant":
            return self.eta0
        return self.eta0 / float(epoch + 1) ** self.power_t

    def _binary_update(self, w, b, Xb, y01, eta):
        """One mini-batch SGD step for a single binary problem."""
        z = Xb @ w + b
        n = Xb.shape[0]
        if self.loss == "log_loss":
            p = _sigmoid(z)
            err = p - y01
            grad_w = Xb.T @ err / n
            grad_b = float(np.mean(err))
        else:  # hinge
            y_signed = 2.0 * y01 - 1.0
            margin = y_signed * z
            active = margin < 1.0
            if np.any(active):
                grad_w = -(Xb[active].T @ y_signed[active]) / n
                grad_b = float(-np.mean(y_signed[active]))
            else:
                grad_w = np.zeros_like(w)
                grad_b = 0.0
        if self.penalty == "l2":
            grad_w = grad_w + self.alpha * w
        return w - eta * grad_w, b - eta * grad_b

    def _binary_loss(self, w, b, X, y01):
        z = X @ w + b
        if self.loss == "log_loss":
            p = _sigmoid(z)
            eps = 1e-15
            loss = -np.mean(y01 * np.log(np.clip(p, eps, 1 - eps))
                           + (1 - y01) * np.log(np.clip(1 - p, eps, 1 - eps)))
        else:
            y_signed = 2.0 * y01 - 1.0
            loss = float(np.mean(np.maximum(0.0, 1.0 - y_signed * z)))
        if self.penalty == "l2":
            loss = loss + 0.5 * self.alpha * float(w @ w)
        return float(loss)

    # -- fitting --------------------------------------------------------
    def fit(self, X, y):
        X, y = self._check_X_y(X, y)
        classes = np.unique(y)
        if len(classes) < 2:
            raise ValueError(
                "need at least 2 classes, got %d" % len(classes))
        self.classes_ = classes
        rng = np.random.default_rng(self.random_state)
        n, p = X.shape
        if len(classes) == 2:
            y01 = (y == classes[1]).astype(float)
            w = np.zeros(p)
            b = 0.0
            for epoch in range(self.n_epochs):
                idx = rng.permutation(n)
                eta = self._eta(epoch)
                for start in range(0, n, self.batch_size):
                    batch = idx[start:start + self.batch_size]
                    w, b = self._binary_update(w, b, X[batch], y01[batch], eta)
                self.n_iter_ += 1
            self.coef_ = w
            self.intercept_ = float(b)
            self.loss_ = self._binary_loss(w, b, X, y01)
        else:
            W = np.zeros((len(classes), p))
            B = np.zeros(len(classes))
            losses = []
            for k, c in enumerate(classes):
                y01 = (y == c).astype(float)
                w = np.zeros(p)
                b = 0.0
                for epoch in range(self.n_epochs):
                    idx = rng.permutation(n)
                    eta = self._eta(epoch)
                    for start in range(0, n, self.batch_size):
                        batch = idx[start:start + self.batch_size]
                        w, b = self._binary_update(w, b, X[batch], y01[batch], eta)
                    self.n_iter_ += 1
                W[k] = w
                B[k] = b
                losses.append(self._binary_loss(w, b, X, y01))
            self.coef_ = W
            self.intercept_ = B
            self.loss_ = float(np.mean(losses))
        return self

    def partial_fit(self, X, y, classes=None):
        """One epoch of SGD over the given batch (online learning)."""
        X, y = self._check_X_y(X, y)
        if self.classes_ is None:
            if classes is None:
                raise ValueError(
                    "partial_fit needs `classes` on the first call")
            classes = np.asarray(classes)
            if len(np.unique(classes)) < 2:
                raise ValueError("need at least 2 classes")
            self.classes_ = classes
            n, p = X.shape
            if len(classes) == 2:
                self.coef_ = np.zeros(p)
                self.intercept_ = 0.0
            else:
                self.coef_ = np.zeros((len(classes), p))
                self.intercept_ = np.zeros(len(classes))
        if set(np.unique(y)) - set(self.classes_):
            raise ValueError("y contains classes not seen in the first call")
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        eta = self._eta(self.n_iter_)
        idx = rng.permutation(n)
        if len(self.classes_) == 2:
            w, b = self.coef_, float(self.intercept_)
            for start in range(0, n, self.batch_size):
                batch = idx[start:start + self.batch_size]
                y01 = (y[batch] == self.classes_[1]).astype(float)
                w, b = self._binary_update(w, b, X[batch], y01, eta)
            self.coef_, self.intercept_ = w, b
            y01 = (y == self.classes_[1]).astype(float)
            self.loss_ = self._binary_loss(w, b, X, y01)
        else:
            W, B = self.coef_, self.intercept_
            for k, c in enumerate(self.classes_):
                y01 = (y == c).astype(float)
                w, b = W[k], float(B[k])
                for start in range(0, n, self.batch_size):
                    batch = idx[start:start + self.batch_size]
                    w, b = self._binary_update(w, b, X[batch], y01[batch], eta)
                W[k], B[k] = w, b
            self.coef_, self.intercept_ = W, B
        self.n_iter_ += 1
        return self

    # -- prediction -----------------------------------------------------
    def decision_function(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional, got shape %s" % (X.shape,))
        if X.shape[1] != self.coef_.shape[-1]:
            raise ValueError(
                "X has %d features but model expects %d"
                % (X.shape[1], self.coef_.shape[-1]))
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        if self.coef_.ndim == 1:
            return X @ self.coef_ + self.intercept_
        return X @ self.coef_.T + self.intercept_

    def predict(self, X):
        scores = self.decision_function(X)
        if len(self.classes_) == 2:
            return np.where(scores >= 0, self.classes_[1], self.classes_[0])
        return self.classes_[np.argmax(scores, axis=1)]

    def predict_proba(self, X):
        if self.loss != "log_loss":
            raise ValueError(
                "predict_proba is only available with loss='log_loss', "
                "got %r" % (self.loss,))
        scores = self.decision_function(X)
        if len(self.classes_) == 2:
            p1 = _sigmoid(scores)
            return np.column_stack([1.0 - p1, p1])
        z = scores - np.max(scores, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))
