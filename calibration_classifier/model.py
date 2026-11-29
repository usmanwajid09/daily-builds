"""Probability calibration from scratch (numpy only).

A classifier's raw scores are often miscalibrated (e.g. systematically
over- or under-confident). This module fits a calibrator on held-out
scores and labels:

* ``"platt"`` — Platt scaling: a logistic regression on the scores,
  ``p = sigmoid(a * z + b)`` with ``z`` the standardised score, fitted
  by Newton iterations.
* ``"isotonic"`` — isotonic-style binning: scores are split into
  quantile bins, each bin gets its empirical positive rate, and the
  pool-adjacent-violators algorithm (PAVA) enforces monotone rates.

Also provides reliability metrics: the Brier score and the expected
calibration error (ECE).
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def brier_score(y_true, proba) -> float:
    """Mean squared error between predicted probabilities and labels."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    if y.ndim != 1 or p.ndim != 1:
        raise ValueError("y_true and proba must be 1-dimensional")
    if len(y) != len(p):
        raise ValueError(
            "y_true and proba have inconsistent lengths: %d vs %d"
            % (len(y), len(p)))
    if len(y) == 0:
        raise ValueError("need at least 1 sample")
    if not np.all(np.isfinite(p)):
        raise ValueError("proba must contain only finite values")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("proba values must lie in [0, 1]")
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("y_true must contain only 0 and 1")
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    """ECE: weighted mean |accuracy - confidence| over probability bins."""
    if not isinstance(n_bins, int) or isinstance(n_bins, bool):
        raise ValueError("n_bins must be an integer")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1, got %r" % (n_bins,))
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(proba, dtype=float)
    if y.ndim != 1 or p.ndim != 1:
        raise ValueError("y_true and proba must be 1-dimensional")
    if len(y) != len(p):
        raise ValueError(
            "y_true and proba have inconsistent lengths: %d vs %d"
            % (len(y), len(p)))
    if len(y) == 0:
        raise ValueError("need at least 1 sample")
    if not np.all(np.isfinite(p)):
        raise ValueError("proba must contain only finite values")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("proba values must lie in [0, 1]")
    if not set(np.unique(y)) <= {0.0, 1.0}:
        raise ValueError("y_true must contain only 0 and 1")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (p > lo) & (p <= hi) if b > 0 else (p >= lo) & (p <= hi)
        if not np.any(in_bin):
            continue
        acc = float(np.mean(y[in_bin]))
        conf = float(np.mean(p[in_bin]))
        ece += (np.sum(in_bin) / len(y)) * abs(acc - conf)
    return float(ece)


def _pava(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Pool adjacent violators: weighted isotonic (non-decreasing) fit."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    levels = list(values)
    wts = list(weights)
    counts = [1] * len(values)
    i = 0
    while i < len(levels) - 1:
        if levels[i] <= levels[i + 1]:
            i += 1
        else:
            pooled_w = wts[i] + wts[i + 1]
            pooled_v = (levels[i] * wts[i] + levels[i + 1] * wts[i + 1]) / pooled_w
            levels[i:i + 2] = [pooled_v]
            wts[i:i + 2] = [pooled_w]
            counts[i:i + 2] = [counts[i] + counts[i + 1]]
            if i > 0:
                i -= 1
    out = np.empty(len(values))
    pos = 0
    for level, count in zip(levels, counts):
        out[pos:pos + count] = level
        pos += count
    return out


class ProbabilityCalibrator:
    """Calibrate classifier scores into probabilities.

    Parameters
    ----------
    method : {"platt", "isotonic"}
        Calibration method.
    n_bins : int
        Number of quantile bins for the isotonic method; must be >= 2.
    """

    def __init__(self, method: str = "platt", n_bins: int = 10):
        if method not in ("platt", "isotonic"):
            raise ValueError(
                "method must be 'platt' or 'isotonic', got %r" % (method,))
        if not isinstance(n_bins, int) or isinstance(n_bins, bool):
            raise ValueError("n_bins must be an integer")
        if n_bins < 2:
            raise ValueError("n_bins must be at least 2, got %r" % (n_bins,))
        self.method = method
        self.n_bins = n_bins
        self.a_ = None
        self.b_ = None
        self.score_mean_ = None
        self.score_std_ = None
        self.bin_edges_ = None
        self.bin_values_ = None

    def fit(self, scores, y):
        scores = np.asarray(scores, dtype=float)
        if scores.ndim != 1:
            raise ValueError("scores must be 1-dimensional, got shape %s"
                             % (scores.shape,))
        if len(scores) < 10:
            raise ValueError(
                "need at least 10 samples to fit a calibrator, got %d"
                % len(scores))
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores must contain only finite values")
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError("y must be 1-dimensional, got shape %s" % (y.shape,))
        if len(y) != len(scores):
            raise ValueError(
                "scores and y have inconsistent lengths: %d vs %d"
                % (len(scores), len(y)))
        if not set(np.unique(y)) <= {0, 1}:
            raise ValueError("y must contain only 0 and 1")
        if len(np.unique(y)) < 2:
            raise ValueError("y must contain both classes 0 and 1")
        if self.method == "platt":
            self._fit_platt(scores, y.astype(float))
        else:
            self._fit_isotonic(scores, y.astype(float))
        return self

    def _fit_platt(self, scores, y):
        mean = float(np.mean(scores))
        std = float(np.std(scores))
        if std == 0:
            raise ValueError("scores are constant; Platt scaling cannot fit")
        self.score_mean_ = mean
        self.score_std_ = std
        z = (scores - mean) / std
        # Newton iterations for logistic regression on (z, y).
        a, b = 1.0, 0.0
        for _ in range(100):
            p = _sigmoid(a * z + b)
            grad = np.array([np.sum((p - y) * z), np.sum(p - y)])
            w = p * (1.0 - p)
            hess = np.array([
                [np.sum(w * z * z) + 1e-8, np.sum(w * z)],
                [np.sum(w * z), np.sum(w) + 1e-8],
            ])
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(hess, grad, rcond=None)[0]
            a -= float(step[0])
            b -= float(step[1])
            if np.max(np.abs(step)) < 1e-8:
                break
        self.a_ = float(a)
        self.b_ = float(b)

    def _fit_isotonic(self, scores, y):
        order = np.argsort(scores)
        s_sorted = scores[order]
        y_sorted = y[order]
        edges = np.unique(np.quantile(s_sorted, np.linspace(0, 1, self.n_bins + 1)))
        if len(edges) < 3:
            raise ValueError(
                "scores have too few distinct values for %d bins" % self.n_bins)
        # Bin index for each sorted score (right edge inclusive on last bin).
        bin_idx = np.searchsorted(edges, s_sorted, side="right") - 1
        bin_idx = np.clip(bin_idx, 0, len(edges) - 2)
        rates, weights = [], []
        for b in range(len(edges) - 1):
            in_bin = bin_idx == b
            if np.any(in_bin):
                rates.append(float(np.mean(y_sorted[in_bin])))
                weights.append(float(np.sum(in_bin)))
        rates = _pava(np.array(rates), np.array(weights))
        self.bin_edges_ = edges
        self.bin_values_ = rates

    def _check_fitted(self):
        if self.method == "platt" and self.a_ is None:
            raise ValueError("calibrator is not fitted yet; call fit first")
        if self.method == "isotonic" and self.bin_values_ is None:
            raise ValueError("calibrator is not fitted yet; call fit first")

    def predict_proba(self, scores):
        """Calibrated probability of class 1 for each score."""
        self._check_fitted()
        scores = np.asarray(scores, dtype=float)
        if scores.ndim != 1:
            raise ValueError("scores must be 1-dimensional, got shape %s"
                             % (scores.shape,))
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores must contain only finite values")
        if self.method == "platt":
            z = (scores - self.score_mean_) / self.score_std_
            p = _sigmoid(self.a_ * z + self.b_)
        else:
            idx = np.searchsorted(self.bin_edges_, scores, side="right") - 1
            idx = np.clip(idx, 0, len(self.bin_values_) - 1)
            p = self.bin_values_[idx]
        return np.clip(p, 0.0, 1.0)

    def predict_proba_2d(self, scores):
        """Two-column ``[[P(0), P(1)], ...]`` probabilities."""
        p = self.predict_proba(scores)
        return np.column_stack([1.0 - p, p])
