"""Multi-output ridge regression with a shared design matrix.

Predicts several targets at once (e.g. tomorrow's temperature *and*
humidity, or x/y/z coordinates) by fitting one ridge regression per
target on the same features.  Because every target shares the design
matrix, a single factorisation-style solve
``(X^T X + alpha I) B = X^T Y`` produces all coefficient vectors at
once -- exactly equivalent to fitting each target separately, but
faster and with one consistent regularisation strength.  Features and
targets are centred, so the intercept is never penalised.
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


def _validate_Y(Y, n):
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    if Y.ndim != 2 or Y.shape[0] != n or Y.shape[1] == 0:
        raise ValueError(
            f"Y must be 2D with one row per sample and >= 1 target, "
            f"got shape {Y.shape}")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y must contain only finite values")
    return Y


class MultiOutputRidge:
    """Ridge regression for multiple simultaneous targets.

    Parameters
    ----------
    alpha : float
        L2 penalty strength (>= 0) shared by all targets; the
        intercept of each target is not penalised.

    Attributes
    ----------
    coef_ : (n_targets, n_features) coefficient matrix.
    intercept_ : (n_targets,) intercepts.
    n_targets_ : number of targets fitted.
    """

    def __init__(self, alpha=1.0):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = float(alpha)

    def fit(self, X, Y):
        X = _validate_X(X)
        Y = _validate_Y(Y, len(X))
        self.n_features_in_ = X.shape[1]
        self.n_targets_ = Y.shape[1]
        x_mean, y_mean = X.mean(axis=0), Y.mean(axis=0)
        Xc, Yc = X - x_mean, Y - y_mean
        gram = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        # One solve, all targets: B is (n_features, n_targets).
        B = np.linalg.solve(gram, Xc.T @ Yc)
        self.coef_ = B.T
        self.intercept_ = y_mean - x_mean @ B
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("MultiOutputRidge is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X @ self.coef_.T + self.intercept_

    def score(self, X, Y):
        """Mean R^2 across targets (uniform average)."""
        Y = _validate_Y(Y, len(np.asarray(X)))
        if Y.shape[1] != self.n_targets_:
            raise ValueError(
                f"Y has {Y.shape[1]} targets, expected {self.n_targets_}")
        pred = self.predict(X)
        ss_res = np.sum((Y - pred) ** 2, axis=0)
        ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
        if np.any(ss_tot == 0):
            raise ValueError("R^2 is undefined for a constant target")
        return float(np.mean(1.0 - ss_res / ss_tot))

    def score_per_target(self, X, Y):
        """R^2 for each target separately, as an array."""
        Y = _validate_Y(Y, len(np.asarray(X)))
        if Y.shape[1] != self.n_targets_:
            raise ValueError(
                f"Y has {Y.shape[1]} targets, expected {self.n_targets_}")
        pred = self.predict(X)
        ss_res = np.sum((Y - pred) ** 2, axis=0)
        ss_tot = np.sum((Y - Y.mean(axis=0)) ** 2, axis=0)
        if np.any(ss_tot == 0):
            raise ValueError("R^2 is undefined for a constant target")
        return 1.0 - ss_res / ss_tot
