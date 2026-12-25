"""Quantile regression via iteratively reweighted least squares.

Ordinary least squares fits the conditional *mean* of ``y``; quantile
regression fits a conditional *quantile* — the median (``tau=0.5``),
the 90th percentile (``tau=0.9``), and so on.  That makes it robust
to outliers and able to describe how spread changes with ``x``
(fitting several taus gives a prediction interval, not just a line).

The fit minimises the pinball loss
``rho_tau(r) = r * tau`` for ``r >= 0`` and ``r * (tau - 1)`` for
``r < 0``, where ``r = y - prediction``.  There is no closed form,
so we use IRLS: each iteration solves a weighted least-squares
problem with weights ``|tau - 1(r < 0)| / max(|r|, delta)``, starting
from the OLS fit and annealing ``delta`` towards zero so the smoothed
objective approaches the true pinball loss.  The coefficients with
the best true pinball loss seen along the way are kept, which makes
the procedure stable even if late iterations oscillate around a kink.

Only numpy is used.  ``X`` may be 1-D (single feature) or 2-D.
"""

from __future__ import annotations

import numpy as np

__all__ = ["QuantileRegressor", "pinball_loss", "fit_quantiles"]


def _validate_tau(tau):
    if isinstance(tau, bool) or not isinstance(
            tau, (int, float, np.integer, np.floating)):
        raise ValueError(f"tau must be a number in (0, 1), got {tau!r}")
    tau = float(tau)
    if not np.isfinite(tau) or not 0.0 < tau < 1.0:
        raise ValueError(f"tau must lie strictly between 0 and 1, got {tau}")
    return tau


def _validate_X(X, *, name="X"):
    if isinstance(X, np.ndarray) and X.dtype == object:
        raise ValueError(f"{name} must be a numeric array, got dtype object")
    try:
        arr = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array: {exc}") from exc
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(
            f"{name} must be 1-D or 2-D, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_y(y, n_samples):
    if isinstance(y, np.ndarray) and y.dtype == object:
        raise ValueError("y must be a numeric array, got dtype object")
    try:
        arr = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"y must be a numeric array: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"y must be 1-D, got shape {arr.shape}")
    if arr.shape[0] != n_samples:
        raise ValueError(
            f"X and y disagree: {n_samples} samples vs {arr.shape[0]} "
            f"targets")
    if not np.all(np.isfinite(arr)):
        raise ValueError("y must contain only finite values")
    return arr


def pinball_loss(y_true, y_pred, tau):
    """Mean pinball (quantile) loss at level ``tau``; lower is better."""
    tau = _validate_tau(tau)
    try:
        true = np.asarray(y_true, dtype=float)
        pred = np.asarray(y_pred, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"y_true and y_pred must be numeric: {exc}") from exc
    if true.shape != pred.shape or true.size == 0:
        raise ValueError(
            f"y_true and y_pred must be non-empty with equal shapes, got "
            f"{true.shape} and {pred.shape}")
    if not (np.all(np.isfinite(true)) and np.all(np.isfinite(pred))):
        raise ValueError("y_true and y_pred must contain only finite values")
    residual = true - pred
    return float(np.mean(np.where(residual >= 0,
                                   tau * residual,
                                   (tau - 1.0) * residual)))


class QuantileRegressor:
    """Linear quantile regression for one ``tau`` in (0, 1).

    Parameters: ``tau`` (quantile level), ``fit_intercept``,
    ``max_iter`` (IRLS iterations) and ``tol`` (stop when the pinball
    loss improves by less than this, relative to its scale).
    """

    def __init__(self, tau=0.5, fit_intercept=True, max_iter=200, tol=1e-10):
        self.tau = _validate_tau(tau)
        if not isinstance(fit_intercept, bool):
            raise ValueError(
                f"fit_intercept must be a bool, got {fit_intercept!r}")
        self.fit_intercept = fit_intercept
        if isinstance(max_iter, bool) or not isinstance(
                max_iter, (int, np.integer)) or max_iter < 1:
            raise ValueError(
                f"max_iter must be a positive integer, got {max_iter!r}")
        self.max_iter = int(max_iter)
        if isinstance(tol, bool) or not isinstance(
                tol, (int, float, np.integer, np.floating)) \
                or not np.isfinite(tol) or tol <= 0:
            raise ValueError(f"tol must be a positive number, got {tol!r}")
        self.tol = float(tol)
        self.coef_ = None
        self.intercept_ = None
        self.n_iter_ = 0
        self.loss_ = None

    def _design(self, X):
        if self.fit_intercept:
            return np.column_stack([np.ones(len(X)), X])
        return X

    def fit(self, X, y):
        """Fit by annealed IRLS and return ``self``."""
        X = _validate_X(X)
        y = _validate_y(y, len(X))
        design = self._design(X)
        if len(X) < design.shape[1]:
            raise ValueError(
                f"need at least {design.shape[1]} samples to fit "
                f"{X.shape[1]} feature(s)"
                f"{' plus intercept' if self.fit_intercept else ''}, "
                f"got {len(X)}")
        # Start from ordinary least squares.
        beta, *_ = np.linalg.lstsq(design, y, rcond=None)
        best_beta = beta.copy()
        best_loss = pinball_loss(y, design @ beta, self.tau)
        scale = max(float(np.std(y)), 1.0)
        delta = 0.1 * scale
        ridge = 1e-10 * scale
        previous_loss = best_loss
        for iteration in range(1, self.max_iter + 1):
            residual = y - design @ beta
            weights = np.abs(self.tau - (residual < 0)) \
                / np.maximum(np.abs(residual), delta)
            root_w = np.sqrt(weights)
            weighted = design * root_w[:, None]
            # Tiny ridge keeps the normal equations safely solvable.
            normal = weighted.T @ weighted \
                + ridge * np.eye(design.shape[1])
            try:
                beta = np.linalg.solve(normal, weighted.T @ (y * root_w))
            except np.linalg.LinAlgError:
                beta, *_ = np.linalg.lstsq(weighted, y * root_w, rcond=None)
            loss = pinball_loss(y, design @ beta, self.tau)
            if loss < best_loss:
                best_loss, best_beta = loss, beta.copy()
            delta = max(delta * 0.7, 1e-9 * scale)
            self.n_iter_ = iteration
            if abs(previous_loss - loss) <= self.tol * max(1.0, abs(loss)) \
                    and delta <= 1e-7 * scale:
                break
            previous_loss = loss
        if self.fit_intercept:
            self.intercept_ = float(best_beta[0])
            self.coef_ = best_beta[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coef_ = best_beta.copy()
        self.loss_ = float(best_loss)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        """Predict the ``tau``-quantile of ``y`` for each row of ``X``."""
        if self.coef_ is None:
            raise ValueError("QuantileRegressor is not fitted yet; call fit()")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} feature(s) but the model was fitted "
                f"with {self.n_features_in_}")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        """Mean pinball loss on ``(X, y)`` at this model's tau (lower wins)."""
        return pinball_loss(_validate_y(y, len(_validate_X(X))),
                             self.predict(X), self.tau)


def fit_quantiles(X, y, taus):
    """Fit one regressor per tau; returns ``{tau: QuantileRegressor}``.

    Fitting several taus (e.g. 0.1 / 0.5 / 0.9) gives a median line
    with an 80% prediction band.  Taus must be distinct values in
    (0, 1).  Note independently fitted quantiles can occasionally
    cross on sparse data; that is a property of the estimator, not
    an error.
    """
    try:
        tau_list = list(taus)
    except TypeError as exc:
        raise ValueError(f"taus must be an iterable of numbers: {exc}") from exc
    if not tau_list:
        raise ValueError("taus must contain at least one quantile level")
    validated = [_validate_tau(tau) for tau in tau_list]
    if len(set(validated)) != len(validated):
        raise ValueError(f"taus must be distinct, got {tau_list!r}")
    # Validate data once up front so bad input fails before any fitting.
    X_arr = _validate_X(X)
    _validate_y(y, len(X_arr))
    return {tau: QuantileRegressor(tau=tau).fit(X_arr, y)
            for tau in validated}
