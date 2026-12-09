"""Orthogonal Matching Pursuit (OMP) sparse regression.

Greedily add the predictor most correlated with the current residual,
then refit ordinary least squares on the active set (the "orthogonal"
step, so the residual stays orthogonal to every selected predictor).
Stops after ``n_nonzero_coefs`` predictors or when the residual norm
falls below ``tol``.  Predictors are centred and scaled to unit length
for the selection step; coefficients are reported on the original scale.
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
    return y


class OrthogonalMatchingPursuit:
    """OMP regressor.

    Parameters
    ----------
    n_nonzero_coefs : int or None
        Number of predictors to select (default ``min(n_samples,
        n_features) // 10``-style heuristic is avoided: default is
        ``min(n_samples, n_features)`` capped by ``tol``).
    tol : float or None
        Stop early when ``||residual|| <= tol``.
    """

    def __init__(self, n_nonzero_coefs=None, tol=None):
        if n_nonzero_coefs is not None and int(n_nonzero_coefs) < 1:
            raise ValueError("n_nonzero_coefs must be >= 1 or None")
        if tol is not None and tol < 0:
            raise ValueError("tol must be >= 0 or None")
        self.n_nonzero_coefs = (None if n_nonzero_coefs is None
                                else int(n_nonzero_coefs))
        self.tol = None if tol is None else float(tol)

    def fit(self, X, y):
        X = _validate_X(X)
        y = _validate_y(y, len(X))
        n, p = X.shape
        self.n_features_in_ = p
        self.x_mean_ = X.mean(axis=0)
        self.y_mean_ = float(y.mean())
        Xc = X - self.x_mean_
        yc = y - self.y_mean_
        norms = np.linalg.norm(Xc, axis=0)
        safe_norms = np.where(norms == 0, 1.0, norms)
        Xn = Xc / safe_norms
        max_steps = min(n, p) if self.n_nonzero_coefs is None else min(
            self.n_nonzero_coefs, p)

        active, residual = [], yc.copy()
        coef = np.zeros(p)
        self.residual_norms_ = [float(np.linalg.norm(residual))]
        for _ in range(max_steps):
            if self.tol is not None and np.linalg.norm(residual) <= self.tol:
                break
            corr = np.abs(Xn.T @ residual)
            corr[active] = -np.inf
            corr[norms == 0] = -np.inf        # constant columns never enter
            j = int(np.argmax(corr))
            if not np.isfinite(corr[j]) or corr[j] <= 1e-14:
                break
            active.append(j)
            # Orthogonal step: OLS on the active set (original scale).
            sol, *_ = np.linalg.lstsq(Xc[:, active], yc, rcond=None)
            coef = np.zeros(p)
            coef[active] = sol
            residual = yc - Xc @ coef
            self.residual_norms_.append(float(np.linalg.norm(residual)))

        self.active_set_ = np.array(active, dtype=int)
        self.coef_ = coef
        self.intercept_ = float(self.y_mean_ - self.x_mean_ @ coef)
        self.n_iter_ = len(active)
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError(
                "OrthogonalMatchingPursuit is not fitted yet; call fit(X, y) first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        y = _validate_y(y, len(np.asarray(X)))
        ss_res = float(np.sum((y - self.predict(X)) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            raise ValueError("R^2 is undefined when y is constant")
        return 1.0 - ss_res / ss_tot
