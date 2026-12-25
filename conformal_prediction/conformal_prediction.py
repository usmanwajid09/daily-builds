"""Split conformal prediction: distribution-free prediction intervals.

Calibrate on held-out residuals, then widen point predictions by a
finite-sample corrected quantile of the absolute residuals. Under
exchangeability the interval covers the true value with probability
at least ``1 - alpha``.
"""

import math

import numpy as np


def conformal_quantile(scores, alpha=0.1):
    """Finite-sample corrected (1-alpha) quantile of nonconformity scores."""
    scores = np.asarray(scores, dtype=float).ravel()
    if scores.size == 0:
        raise ValueError("scores must not be empty")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    if np.any(scores < 0):
        raise ValueError("nonconformity scores must be non-negative")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    n = scores.size
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return float("inf")
    return float(np.sort(scores)[rank - 1])


class ConformalRegressor:
    """Wraps point predictions with calibrated prediction intervals."""

    def __init__(self, alpha=0.1):
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = float(alpha)
        self.qhat_ = None
        self.n_calibration_ = 0

    def calibrate(self, y_true, y_pred):
        """Compute qhat from calibration residuals |y - yhat|."""
        y_true = np.asarray(y_true, dtype=float).ravel()
        y_pred = np.asarray(y_pred, dtype=float).ravel()
        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same length")
        if y_true.size == 0:
            raise ValueError("calibration set must not be empty")
        if not (np.all(np.isfinite(y_true)) and np.all(np.isfinite(y_pred))):
            raise ValueError("calibration values must be finite")
        self.qhat_ = conformal_quantile(np.abs(y_true - y_pred), self.alpha)
        self.n_calibration_ = int(y_true.size)
        return self

    def _check_calibrated(self):
        if self.qhat_ is None:
            raise RuntimeError("call calibrate() before predicting intervals")

    @property
    def width(self):
        """Full interval width (2 * qhat)."""
        self._check_calibrated()
        return 2.0 * self.qhat_

    def predict_interval(self, y_pred):
        """Return (lower, upper) arrays around point predictions."""
        self._check_calibrated()
        y_pred = np.asarray(y_pred, dtype=float).ravel()
        if y_pred.size == 0:
            raise ValueError("y_pred must not be empty")
        if not np.all(np.isfinite(y_pred)):
            raise ValueError("y_pred must be finite")
        return y_pred - self.qhat_, y_pred + self.qhat_

    def coverage(self, y_true, y_pred):
        """Empirical fraction of true values inside the interval."""
        y_true = np.asarray(y_true, dtype=float).ravel()
        lower, upper = self.predict_interval(y_pred)
        if y_true.shape != lower.shape:
            raise ValueError("y_true and y_pred must have the same length")
        return float(np.mean((y_true >= lower) & (y_true <= upper)))

    def mean_width(self, y_pred):
        lower, upper = self.predict_interval(y_pred)
        return float(np.mean(upper - lower))
