"""Principal Component Regression (PCR) from scratch (numpy only).

Runs PCA on the centred features (via SVD), keeps the first
``n_components`` principal components, then fits ordinary least squares
on the component scores. This tames multicollinearity: the regression
sees a few orthogonal directions instead of many correlated raw features.
"""
from __future__ import annotations

import numpy as np


class PCRRegressor:
    """Principal Component Regression.

    Parameters
    ----------
    n_components : int
        Number of principal components to keep; must satisfy
        ``1 <= n_components <= min(n_samples, n_features)``.
    fit_intercept : bool
        Whether to fit an intercept (via centring X and y).
    """

    def __init__(self, n_components: int = 2, fit_intercept: bool = True):
        if not isinstance(n_components, int) or isinstance(n_components, bool):
            raise ValueError("n_components must be an integer")
        if n_components < 1:
            raise ValueError(
                "n_components must be at least 1, got %r" % (n_components,))
        if not isinstance(fit_intercept, bool):
            raise ValueError("fit_intercept must be a bool")
        self.n_components = n_components
        self.fit_intercept = fit_intercept
        self.components_ = None
        self.explained_variance_ratio_ = None
        self.coef_ = None
        self.intercept_ = None
        self.n_features_in_ = None
        self.X_mean_ = None
        self.y_mean_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional, got shape %s" % (X.shape,))
        if X.shape[0] < 2:
            raise ValueError("need at least 2 samples, got %d" % X.shape[0])
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            raise ValueError("y must be 1-dimensional, got shape %s" % (y.shape,))
        if len(y) != X.shape[0]:
            raise ValueError(
                "X and y have inconsistent lengths: %d vs %d"
                % (X.shape[0], len(y)))
        n, p = X.shape
        max_comp = min(n, p)
        if self.n_components > max_comp:
            raise ValueError(
                "n_components=%d exceeds min(n_samples, n_features)=%d"
                % (self.n_components, max_comp))
        self.n_features_in_ = p
        if self.fit_intercept:
            self.X_mean_ = np.mean(X, axis=0)
            self.y_mean_ = float(np.mean(y))
        else:
            self.X_mean_ = np.zeros(p)
            self.y_mean_ = 0.0
        Xc = X - self.X_mean_
        yc = y - self.y_mean_
        # SVD of the centred design matrix.
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        total_var = float(np.sum(s ** 2))
        if total_var == 0:
            raise ValueError("X has zero variance; cannot compute components")
        var_ratio = (s ** 2) / total_var
        k = self.n_components
        self.components_ = Vt[:k]
        self.explained_variance_ratio_ = var_ratio[:k]
        # OLS on the component scores.
        Z = Xc @ self.components_.T
        coef_z, _, _, _ = np.linalg.lstsq(Z, yc, rcond=None)
        self.coef_ = self.components_.T @ coef_z
        self.intercept_ = float(self.y_mean_ - self.X_mean_ @ self.coef_)
        return self

    def _check_fitted(self):
        if self.coef_ is None:
            raise ValueError("model is not fitted yet; call fit first")

    def transform(self, X):
        """Project X onto the fitted principal components."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional, got shape %s" % (X.shape,))
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has %d features but model expects %d"
                % (X.shape[1], self.n_features_in_))
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        return (X - self.X_mean_) @ self.components_.T

    def predict(self, X):
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional, got shape %s" % (X.shape,))
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has %d features but model expects %d"
                % (X.shape[1], self.n_features_in_))
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        """R^2 of the predictions."""
        y = np.asarray(y, dtype=float)
        pred = self.predict(X)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot == 0:
            raise ValueError("cannot compute R^2: y has zero variance")
        return 1.0 - ss_res / ss_tot
