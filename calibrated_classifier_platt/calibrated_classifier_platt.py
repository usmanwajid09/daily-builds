"""Platt-scaling probability calibration for a linear scorer.

Many classifiers rank well but output badly calibrated scores: a
margin of 2.0 does not mean "88% sure".  Platt scaling fits a
one-dimensional logistic regression ``p = sigmoid(a * s + b)`` on the
base scorer's margins ``s``, using held-out calibration data the base
scorer never trained on, so the fitted sigmoid maps margins to honest
probabilities.  Here the base scorer is a linear hinge-loss (SVM-style)
classifier trained by full-batch gradient descent -- its margins have
no probabilistic meaning, which is exactly what calibration fixes.
Quality is reported with Brier score and log loss before/after.
Binary classification only.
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


def _sigmoid(z):
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))),
                    np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))))


def _check_binary(y_true, prob):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(prob, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and prob must be non-empty 1D arrays of equal length")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("y_true must contain only 0/1 values")
    if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
        raise ValueError("prob values must lie in [0, 1]")
    return y, p


def brier_score(y_true, prob):
    """Mean squared error between 0/1 labels and predicted probabilities."""
    y, p = _check_binary(y_true, prob)
    return float(np.mean((p - y) ** 2))


def log_loss(y_true, prob, eps=1e-15):
    """Mean negative log-likelihood of 0/1 labels under ``prob``."""
    y, p = _check_binary(y_true, prob)
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _fit_platt(scores, y01, reg=1e-4, n_iter=100):
    """Newton iterations for sigmoid(a*s + b); returns (a, b)."""
    s = np.asarray(scores, dtype=float)
    theta = np.array([1.0, 0.0])  # a, b
    design = np.column_stack([s, np.ones_like(s)])
    for _ in range(n_iter):
        p = _sigmoid(design @ theta)
        grad = design.T @ (p - y01) / len(s) + reg * np.array([theta[0], 0.0])
        w = np.maximum(p * (1.0 - p), 1e-12)
        hess = (design.T * w) @ design / len(s) + reg * np.diag([1.0, 0.0])
        step = np.linalg.solve(hess + 1e-12 * np.eye(2), grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(theta[0]), float(theta[1])


class CalibratedClassifierPlatt:
    """Hinge-loss linear scorer + Platt scaling on a held-out split.

    Parameters
    ----------
    calib_fraction : float in (0, 1)
        Fraction of ``fit`` data held out to fit the Platt sigmoid.
    alpha : float  L2 strength for the base scorer (>= 0).
    eta : float    Full-batch gradient step for the base scorer (> 0).
    n_iter : int   Base-scorer gradient iterations (>= 1).
    random_state : seed for the train/calibration split.

    Attributes
    ----------
    classes_ (2 labels), coef_, intercept_, mean_, scale_,
    platt_a_, platt_b_, n_train_, n_calib_
    """

    def __init__(self, calib_fraction=0.3, alpha=0.01, eta=0.5,
                 n_iter=500, random_state=0):
        if not 0.0 < calib_fraction < 1.0:
            raise ValueError("calib_fraction must lie in (0, 1)")
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if eta <= 0:
            raise ValueError("eta must be > 0")
        if n_iter < 1:
            raise ValueError("n_iter must be >= 1")
        self.calib_fraction = float(calib_fraction)
        self.alpha = float(alpha)
        self.eta = float(eta)
        self.n_iter = int(n_iter)
        self.random_state = random_state

    def fit(self, X, y):
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y must be 1D with one label per row of X")
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                f"Platt calibration needs exactly two classes, "
                f"got {len(self.classes_)}")
        n, p = X.shape
        if n < 10:
            raise ValueError("need at least 10 samples to split train/calibration")
        self.n_features_in_ = p
        rng = np.random.default_rng(self.random_state)
        # Stratified split so both parts contain both classes.
        train_idx, calib_idx = [], []
        for c in self.classes_:
            idx = rng.permutation(np.where(y == c)[0])
            k = max(1, int(round(len(idx) * self.calib_fraction)))
            if len(idx) - k < 1:
                raise ValueError("each class needs at least 2 samples")
            calib_idx.extend(idx[:k])
            train_idx.extend(idx[k:])
        train_idx, calib_idx = np.array(train_idx), np.array(calib_idx)
        self.n_train_, self.n_calib_ = len(train_idx), len(calib_idx)
        Xtr, ytr = X[train_idx], y[train_idx]
        self.mean_ = Xtr.mean(axis=0)
        scale = Xtr.std(axis=0)
        self.scale_ = np.where(scale > 0, scale, 1.0)
        Xs = (Xtr - self.mean_) / self.scale_
        ypm = np.where(ytr == self.classes_[1], 1.0, -1.0)
        w, b = np.zeros(p), 0.0
        for _ in range(self.n_iter):
            margin = ypm * (Xs @ w + b)
            active = margin < 1.0
            grad_w = (-(Xs[active].T @ ypm[active]) / len(Xs)
                      + self.alpha * w)
            grad_b = -ypm[active].sum() / len(Xs)
            w -= self.eta * grad_w
            b -= self.eta * grad_b
        self.coef_, self.intercept_ = w, float(b)
        calib_scores = self.decision_function(X[calib_idx])
        y01 = (y[calib_idx] == self.classes_[1]).astype(float)
        self.platt_a_, self.platt_b_ = _fit_platt(calib_scores, y01)
        return self

    def _check(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError(
                "CalibratedClassifierPlatt is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X

    def decision_function(self, X):
        """Raw base-scorer margin (positive favours classes_[1])."""
        X = self._check(X)
        return (X - self.mean_) / self.scale_ @ self.coef_ + self.intercept_

    def predict_proba_uncalibrated(self, X):
        """Naive sigmoid(margin) probabilities, before Platt scaling."""
        p1 = _sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p1, p1])

    def predict_proba(self, X):
        """Platt-calibrated probabilities, columns ordered as classes_."""
        scores = self.decision_function(X)
        p1 = _sigmoid(self.platt_a_ * scores + self.platt_b_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[idx]

    def score(self, X, y):
        y = np.asarray(y)
        pred = self.predict(X)
        if y.ndim != 1 or len(y) != len(pred):
            raise ValueError("y must be 1D with one label per row of X")
        return float(np.mean(pred == y))

    def calibration_report(self, X, y):
        """Brier score and log loss before vs after Platt scaling."""
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(np.asarray(X)):
            raise ValueError("y must be 1D with one label per row of X")
        if not np.all(np.isin(y, self.classes_)):
            raise ValueError("y contains labels not seen during fit")
        y01 = (y == self.classes_[1]).astype(float)
        before = self.predict_proba_uncalibrated(X)[:, 1]
        after = self.predict_proba(X)[:, 1]
        return {
            "brier_before": brier_score(y01, before),
            "brier_after": brier_score(y01, after),
            "logloss_before": log_loss(y01, before),
            "logloss_after": log_loss(y01, after),
            "accuracy": self.score(X, y),
        }
