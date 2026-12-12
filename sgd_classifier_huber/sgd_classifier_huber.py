"""SGD linear classifier with modified Huber loss.

For margin ``z = y * f(x)`` (``y`` in {-1, +1}) the modified Huber
loss is 0 when ``z >= 1``, ``(1 - z)^2`` when ``-1 <= z < 1``, and
``-4z`` when ``z < -1``: quadratic near the boundary like logistic
loss, linear in the far tail so outliers cannot dominate, and exactly
zero once a point is classified with margin.  Unlike hinge loss it is
smooth, and unlike log loss it yields a direct probability estimate
``p = clip((f + 1) / 2, 0, 1)``.  Training is stochastic gradient
descent with L2 regularisation on standardised features; multiclass
problems use one-vs-rest.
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


def modified_huber_loss(margin):
    """Elementwise modified Huber loss for margins ``z = y * f(x)``."""
    z = np.asarray(margin, dtype=float)
    return np.where(z >= 1.0, 0.0,
                    np.where(z >= -1.0, (1.0 - z) ** 2, -4.0 * z))


def _loss_grad_wrt_f(y, f):
    """d loss / d f for labels y in {-1, +1} and scores f."""
    z = y * f
    return np.where(z >= 1.0, 0.0,
                    np.where(z >= -1.0, -2.0 * y * (1.0 - z), -4.0 * y))


class SGDClassifierHuber:
    """Linear SGD classifier, modified Huber loss, L2, standardisation.

    Parameters
    ----------
    alpha : float  L2 strength (>= 0), applied as alpha * ||w||^2 / 2.
    eta0 : float   Initial learning rate (> 0).
    decay : float  Learning rate is eta0 / (1 + decay * step).
    max_iter : int Epochs over the data (>= 1).
    standardize : bool  Centre/scale features using training stats.
    shuffle, random_state : per-epoch shuffling controls.

    Attributes
    ----------
    classes_, coef_ (n_classes, n_features, standardised space),
    intercept_, mean_, scale_, loss_history_ (mean loss per epoch)
    """

    def __init__(self, alpha=0.0001, eta0=0.1, decay=0.01, max_iter=200,
                 standardize=True, shuffle=True, random_state=0):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if eta0 <= 0:
            raise ValueError("eta0 must be > 0")
        if decay < 0:
            raise ValueError("decay must be >= 0")
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1")
        self.alpha = float(alpha)
        self.eta0 = float(eta0)
        self.decay = float(decay)
        self.max_iter = int(max_iter)
        self.standardize = bool(standardize)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def fit(self, X, y):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("y must contain at least two classes")
        n, p = X.shape
        self.n_features_in_ = p
        if self.standardize:
            self.mean_ = X.mean(axis=0)
            scale = X.std(axis=0)
            self.scale_ = np.where(scale > 0, scale, 1.0)
        else:
            self.mean_ = np.zeros(p)
            self.scale_ = np.ones(p)
        Xs = (X - self.mean_) / self.scale_
        # One-vs-rest targets; for binary keep both rows for symmetry.
        Y = np.where(y[None, :] == self.classes_[:, None], 1.0, -1.0)
        rng = np.random.default_rng(self.random_state)
        W = np.zeros((len(self.classes_), p))
        b = np.zeros(len(self.classes_))
        self.loss_history_ = []
        step = 0
        # Polyak-averaged weights over the second half of training:
        # much less noisy than the final SGD iterate.
        W_avg, b_avg, n_avg = np.zeros_like(W), np.zeros_like(b), 0
        for epoch in range(self.max_iter):
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            for i in order:
                eta = self.eta0 / (1.0 + self.decay * step)
                f = W @ Xs[i] + b
                grad_f = _loss_grad_wrt_f(Y[:, i], f)
                W -= eta * (np.outer(grad_f, Xs[i]) + self.alpha * W)
                b -= eta * grad_f
                step += 1
                if epoch >= self.max_iter // 2:
                    n_avg += 1
                    W_avg += (W - W_avg) / n_avg
                    b_avg += (b - b_avg) / n_avg
            margins = Y * (Xs @ W.T + b).T
            self.loss_history_.append(float(
                modified_huber_loss(margins).mean()
                + 0.5 * self.alpha * np.sum(W ** 2)))
        self.coef_, self.intercept_ = (W_avg, b_avg) if n_avg else (W, b)
        return self

    def _check(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("SGDClassifierHuber is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X

    def decision_function(self, X):
        X = self._check(X)
        Xs = (X - self.mean_) / self.scale_
        return Xs @ self.coef_.T + self.intercept_

    def predict(self, X):
        idx = np.argmax(self.decision_function(X), axis=1)
        return self.classes_[idx]

    def predict_proba(self, X):
        """p_c proportional to clip((f_c + 1) / 2, 0, 1), rows normalised."""
        raw = np.clip((self.decision_function(X) + 1.0) / 2.0, 0.0, 1.0)
        totals = raw.sum(axis=1, keepdims=True)
        return np.where(totals > 0, raw / np.maximum(totals, 1e-300),
                        1.0 / raw.shape[1])

    def score(self, X, y):
        y = np.asarray(y)
        pred = self.predict(X)
        if y.ndim != 1 or len(y) != len(pred):
            raise ValueError("y must be 1D with one label per row of X")
        return float(np.mean(pred == y))
