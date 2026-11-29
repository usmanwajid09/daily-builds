"""Iterative (MICE-style) missing-value imputation from scratch (numpy only).

Starts from a column-mean fill, then repeatedly cycles through the
columns that contain missing values: each column is regressed (ridge)
on all the other columns using the rows where it is observed, and its
missing entries are replaced by the regression predictions. The cycle
repeats until the imputations stop changing (``tol``) or ``max_iter``
is reached. Fitted per-column models are kept, so :meth:`transform`
can impute new data with the same recipe.
"""
from __future__ import annotations

import numpy as np


def _ridge_fit(A, b, alpha):
    """Ridge regression with an unpenalised intercept (first column of A)."""
    n, p = A.shape
    penalty = alpha * np.eye(p)
    penalty[0, 0] = 0.0  # do not penalise the intercept
    try:
        return np.linalg.solve(A.T @ A + penalty, A.T @ b)
    except np.linalg.LinAlgError:
        coef, _, _, _ = np.linalg.lstsq(A.T @ A + penalty, A.T @ b, rcond=None)
        return coef


class IterativeImputer:
    """Round-robin regression imputation for missing values.

    Parameters
    ----------
    max_iter : int
        Maximum imputation rounds; must be >= 1.
    tol : float
        Stop when the largest imputed-value change in a round is below
        this; must be > 0.
    alpha : float
        Ridge strength for the per-column regressions; must be >= 0.
    random_state : int or None
        Reserved for reproducibility; the current algorithm is
        deterministic, so this is accepted but unused.
    """

    def __init__(self, max_iter: int = 10, tol: float = 1e-3,
                 alpha: float = 1.0, random_state: int | None = None):
        if not isinstance(max_iter, int) or isinstance(max_iter, bool):
            raise ValueError("max_iter must be an integer")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1, got %r" % (max_iter,))
        if not isinstance(tol, (int, float)) or isinstance(tol, bool):
            raise TypeError("tol must be a number")
        if float(tol) <= 0:
            raise ValueError("tol must be > 0, got %r" % (tol,))
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
            raise TypeError("alpha must be a number")
        if float(alpha) < 0:
            raise ValueError("alpha must be >= 0, got %r" % (alpha,))
        self.max_iter = max_iter
        self.tol = float(tol)
        self.alpha = float(alpha)
        self.random_state = random_state
        self.column_means_ = None
        self.missing_columns_ = None
        self.coef_ = None  # per-column ridge coefficients (incl. intercept)
        self.n_iter_ = 0
        self.n_features_in_ = None

    # -- validation -----------------------------------------------------
    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional, got shape %s" % (X.shape,))
        if X.shape[0] < 1:
            raise ValueError("X must have at least 1 row")
        if np.any(np.isinf(X)):
            raise ValueError("X must not contain infinite values")
        return X

    def _check_fitted(self):
        if self.column_means_ is None:
            raise ValueError("imputer is not fitted yet; call fit first")

    def _design(self, X_filled, col):
        """Design matrix for predicting `col`: intercept + other columns."""
        others = [j for j in range(X_filled.shape[1]) if j != col]
        return np.column_stack([np.ones(X_filled.shape[0]), X_filled[:, others]])

    # -- fitting --------------------------------------------------------
    def fit(self, X):
        X = self._check_X(X)
        self.n_features_in_ = X.shape[1]
        missing_mask = np.isnan(X)
        self.missing_columns_ = np.where(missing_mask.any(axis=0))[0]
        all_missing = np.where(missing_mask.all(axis=0))[0]
        if len(all_missing):
            raise ValueError(
                "column(s) %s are entirely missing; cannot impute them"
                % (all_missing.tolist(),))
        self.column_means_ = np.nanmean(X, axis=0)
        if len(self.missing_columns_) == 0:
            self.coef_ = {}
            self.n_iter_ = 0
            return self
        # Initial fill with column means.
        filled = X.copy()
        for j in range(X.shape[1]):
            filled[missing_mask[:, j], j] = self.column_means_[j]
        # Round-robin regression rounds.
        for it in range(1, self.max_iter + 1):
            max_change = 0.0
            for col in self.missing_columns_:
                obs = ~missing_mask[:, col]
                miss = missing_mask[:, col]
                A = self._design(filled, col)
                coef = _ridge_fit(A[obs], filled[obs, col], self.alpha)
                new_vals = A[miss] @ coef
                change = float(np.max(np.abs(new_vals - filled[miss, col]))) \
                    if np.any(miss) else 0.0
                max_change = max(max_change, change)
                filled[miss, col] = new_vals
            self.n_iter_ = it
            if max_change < self.tol:
                break
        # Refit each column's model on the final filled data and store it.
        self.coef_ = {}
        for col in self.missing_columns_:
            obs = ~missing_mask[:, col]
            A = self._design(filled, col)
            self.coef_[int(col)] = _ridge_fit(A[obs], filled[obs, col], self.alpha)
        return self

    def transform(self, X):
        self._check_fitted()
        X = self._check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has %d features but imputer expects %d"
                % (X.shape[1], self.n_features_in_))
        X = X.copy()
        missing_mask = np.isnan(X)
        if not missing_mask.any():
            return X
        if len(self.coef_) == 0:
            # Fitted on complete data: fall back to column means.
            for j in range(X.shape[1]):
                X[missing_mask[:, j], j] = self.column_means_[j]
            return X
        filled = X.copy()
        for j in range(X.shape[1]):
            filled[missing_mask[:, j], j] = self.column_means_[j]
        for _ in range(self.max_iter):
            max_change = 0.0
            for col in self.missing_columns_:
                miss = missing_mask[:, col]
                if not np.any(miss):
                    continue
                A = self._design(filled, col)
                new_vals = A[miss] @ self.coef_[int(col)]
                change = float(np.max(np.abs(new_vals - filled[miss, col])))
                max_change = max(max_change, change)
                filled[miss, col] = new_vals
            if max_change < self.tol:
                break
        return filled

    def fit_transform(self, X):
        self.fit(X)
        X = self._check_X(X)
        if not np.isnan(X).any():
            return X.copy()
        # Re-run the fitted round-robin on the training data itself.
        return self.transform(X)
