"""Platt scaling: turn raw classifier scores into calibrated probabilities.

Fits a one-feature logistic regression ``P(y=1) = sigmoid(a * score + b)``
by Newton's method (Platt, 1999).  Useful when a model's scores rank well
but are not probabilities (SVM margins, boosted-tree raw scores, ...).
Also provides calibration metrics: Brier score, log loss and expected
calibration error (ECE).
"""
import numpy as np


def _validate_scores(scores):
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or len(s) == 0:
        raise ValueError("scores must be a non-empty 1D array")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must contain only finite values")
    return s


def _validate_y(y, n):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) != n:
        raise ValueError("y must be 1D with one value per score")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("y must be binary with values in {0, 1}")
    if len(np.unique(y)) < 2:
        raise ValueError("y must contain both classes 0 and 1")
    return y


def _validate_probs(y, probs):
    y = np.asarray(y, dtype=float)
    p = np.asarray(probs, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("y and probs must be non-empty 1D arrays of equal length")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("y must be binary with values in {0, 1}")
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("probs must be finite values in [0, 1]")
    return y, p


def brier_score(y, probs):
    """Mean squared error between predicted probability and outcome."""
    y, p = _validate_probs(y, probs)
    return float(np.mean((p - y) ** 2))


def log_loss(y, probs, eps=1e-15):
    """Mean negative log-likelihood of the predicted probabilities."""
    if eps <= 0 or eps >= 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    y, p = _validate_probs(y, probs)
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def expected_calibration_error(y, probs, n_bins=10):
    """ECE: bin-weighted gap between mean predicted prob and positive rate."""
    if int(n_bins) < 1:
        raise ValueError("n_bins must be >= 1")
    y, p = _validate_probs(y, probs)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for i in range(int(n_bins)):
        lo, hi = edges[i], edges[i + 1]
        mask = (p > lo) & (p <= hi) if i else (p >= lo) & (p <= hi)
        if np.any(mask):
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


class PlattScaler:
    """Logistic calibration of raw scores.

    Parameters
    ----------
    regularization : float
        L2 penalty on the slope ``a`` (not the intercept); keeps the fit
        finite on perfectly separable scores.
    max_iter, tol : Newton iteration controls.

    Attributes
    ----------
    coef_ : fitted slope ``a``;  intercept_ : fitted offset ``b``.
    n_iter_ : Newton iterations actually run.
    """

    def __init__(self, regularization=1e-4, max_iter=100, tol=1e-10):
        if regularization < 0:
            raise ValueError("regularization must be >= 0")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        if tol <= 0:
            raise ValueError("tol must be > 0")
        self.regularization = float(regularization)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, scores, y):
        s = _validate_scores(scores)
        y = _validate_y(y, len(s))
        # Platt's smoothed targets avoid infinite slopes on separable data.
        n_pos, n_neg = y.sum(), len(y) - y.sum()
        t = np.where(y == 1, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
        design = np.column_stack([s, np.ones(len(s))])
        # Start at slope 0 (not 1): with large raw scores a slope of 1
        # saturates the sigmoid, the Hessian vanishes and Newton diverges.
        mean_t = t.mean()
        theta = np.array([0.0, np.log(mean_t / (1.0 - mean_t))])
        penalty = np.diag([self.regularization * len(s), 0.0])

        def loss(th):
            z = np.clip(design @ th, -35.0, 35.0)
            return float(np.sum(np.logaddexp(0.0, z) - t * z)
                         + 0.5 * th @ penalty @ th)

        self.n_iter_ = 0
        for iteration in range(1, self.max_iter + 1):
            z = np.clip(design @ theta, -35.0, 35.0)
            p = 1.0 / (1.0 + np.exp(-z))
            grad = design.T @ (p - t) + penalty @ theta
            w = np.maximum(p * (1.0 - p), 1e-12)
            hess = (design.T * w) @ design + penalty
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]
            # Backtracking line search: never accept a loss increase.
            current, shrink = loss(theta), 1.0
            while shrink > 1e-10 and loss(theta - shrink * step) > current:
                shrink *= 0.5
            theta = theta - shrink * step
            self.n_iter_ = iteration
            if np.max(np.abs(shrink * step)) < self.tol:
                break
        self.coef_ = float(theta[0])
        self.intercept_ = float(theta[1])
        return self

    def transform(self, scores):
        """Calibrated P(y=1) for each raw score, as a 1D array."""
        if not hasattr(self, "coef_"):
            raise ValueError("PlattScaler is not fitted yet; call fit first")
        s = _validate_scores(scores)
        z = np.clip(self.coef_ * s + self.intercept_, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict_proba(self, scores):
        """Calibrated probabilities as an (n, 2) array [P(y=0), P(y=1)]."""
        p = self.transform(scores)
        return np.column_stack([1.0 - p, p])

    def predict(self, scores, threshold=0.5):
        """Hard 0/1 predictions at the given probability threshold."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        return (self.transform(scores) >= threshold).astype(int)

    def metrics(self, scores, y):
        """Dict with brier / log_loss / ece of the calibrated probabilities."""
        p = self.transform(scores)
        return {
            "brier": brier_score(y, p),
            "log_loss": log_loss(y, p),
            "ece": expected_calibration_error(y, p),
        }
