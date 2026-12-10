"""Gamma GLM regressor with a log link, fitted by IRLS.

For strictly positive, right-skewed targets (claim sizes, waiting times,
prices) a Gamma generalised linear model models ``E[y] = exp(X @ coef +
intercept)`` with variance proportional to the squared mean.  With a log
link the IRLS weights are constant, so each iteration is an ordinary least
squares solve on the working response ``eta + (y - mu) / mu``.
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


def _validate_y(y, n):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) != n:
        raise ValueError("y must be 1D with one value per row of X")
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite values")
    if np.any(y <= 0):
        raise ValueError("y must be strictly positive for a Gamma model")
    return y


class GammaRegressor:
    """Gamma GLM regressor (log link).

    Parameters
    ----------
    alpha : float
        L2 penalty strength on the coefficients (not the intercept).
        ``0`` (default) is the unpenalised GLM.
    max_iter : int
        Maximum IRLS iterations.
    tol : float
        Stop when the largest coefficient change falls below ``tol``.

    Attributes
    ----------
    coef_, intercept_ : fitted coefficients (log-mean scale).
    dispersion_ : Pearson dispersion estimate phi (Var[y] ~= phi * mu^2).
    n_iter_ : IRLS iterations actually run.
    """

    def __init__(self, alpha=0.0, max_iter=100, tol=1e-8):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        if tol <= 0:
            raise ValueError("tol must be > 0")
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit(self, X, y):
        X = _validate_X(X)
        y = _validate_y(y, len(X))
        n, p = X.shape
        self.n_features_in_ = p
        design = np.column_stack([np.ones(n), X])
        penalty = np.eye(p + 1) * (self.alpha * n)
        penalty[0, 0] = 0.0  # never penalise the intercept

        beta = np.zeros(p + 1)
        beta[0] = np.log(y.mean())
        self.n_iter_ = 0
        for iteration in range(1, self.max_iter + 1):
            eta = np.clip(design @ beta, -30.0, 30.0)
            mu = np.exp(eta)
            z = eta + (y - mu) / mu  # working response, unit weights
            lhs = design.T @ design + penalty
            rhs = design.T @ z
            try:
                new_beta = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                new_beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            self.n_iter_ = iteration
            if np.max(np.abs(new_beta - beta)) < self.tol:
                beta = new_beta
                break
            beta = new_beta

        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:].copy()
        mu = self.predict(X)
        dof = max(n - p - 1, 1)
        self.dispersion_ = float(np.sum(((y - mu) / mu) ** 2) / dof)
        return self

    def _check_fitted(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("GammaRegressor is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X

    def predict(self, X):
        """Predicted mean response, always strictly positive."""
        X = self._check_fitted(X)
        eta = np.clip(X @ self.coef_ + self.intercept_, -30.0, 30.0)
        return np.exp(eta)

    def deviance(self, X, y):
        """Mean Gamma deviance: 2 * mean(-log(y/mu) + (y-mu)/mu). Lower is better."""
        X = self._check_fitted(X)
        y = _validate_y(y, len(X))
        mu = self.predict(X)
        return float(2.0 * np.mean(-np.log(y / mu) + (y - mu) / mu))

    def score(self, X, y):
        """R^2 of the predictions against y (higher is better, 1 is perfect)."""
        X = self._check_fitted(X)
        y = _validate_y(y, len(X))
        ss_res = float(np.sum((y - self.predict(X)) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1.0 - ss_res / ss_tot
