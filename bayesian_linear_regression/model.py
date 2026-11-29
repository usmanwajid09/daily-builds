"""Bayesian linear regression from scratch (numpy only).

Places a Gaussian prior over the weights, ``w ~ N(0, alpha^-1 I)``,
with Gaussian observation noise of precision ``beta``, and computes the
exact Gaussian posterior. Predictions come with a predictive mean and
standard deviation, so uncertainty grows away from the training data.
"""
from __future__ import annotations

import numpy as np


class BayesianLinearRegression:
    """Bayesian linear regression with an exact Gaussian posterior.

    Parameters
    ----------
    alpha : float
        Prior precision of the weights; must be > 0. Larger values pull
        the weights harder towards zero.
    beta : float
        Precision (inverse variance) of the observation noise; must be > 0.
    fit_intercept : bool
        Whether to include an intercept term (also given the prior).
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0,
                 fit_intercept: bool = True):
        if not isinstance(alpha, (int, float)) or isinstance(alpha, bool):
            raise TypeError("alpha must be a number")
        if float(alpha) <= 0:
            raise ValueError("alpha must be > 0, got %r" % (alpha,))
        if not isinstance(beta, (int, float)) or isinstance(beta, bool):
            raise TypeError("beta must be a number")
        if float(beta) <= 0:
            raise ValueError("beta must be > 0, got %r" % (beta,))
        if not isinstance(fit_intercept, bool):
            raise ValueError("fit_intercept must be a bool")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.fit_intercept = fit_intercept
        self.posterior_mean_ = None
        self.posterior_cov_ = None
        self.coef_ = None
        self.intercept_ = None
        self.log_marginal_likelihood_ = None
        self.n_features_in_ = None

    def _augment(self, X):
        if self.fit_intercept:
            return np.column_stack([X, np.ones(X.shape[0])])
        return X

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
        self.n_features_in_ = X.shape[1]
        Xa = self._augment(X)
        n, m = Xa.shape
        # Posterior precision S_N^-1 = alpha * I + beta * X^T X.
        prec = self.alpha * np.eye(m) + self.beta * (Xa.T @ Xa)
        cov = np.linalg.inv(prec)
        mean = self.beta * cov @ (Xa.T @ y)
        self.posterior_mean_ = mean
        self.posterior_cov_ = cov
        if self.fit_intercept:
            self.coef_ = mean[:-1]
            self.intercept_ = float(mean[-1])
        else:
            self.coef_ = mean
            self.intercept_ = 0.0
        # Log marginal likelihood (Bishop, PRML eq. 3.86).
        resid = y - Xa @ mean
        energy = 0.5 * self.beta * float(resid @ resid) \
            + 0.5 * self.alpha * float(mean @ mean)
        sign, logdet = np.linalg.slogdet(prec)
        if sign <= 0:
            raise ValueError("posterior precision is not positive definite")
        self.log_marginal_likelihood_ = float(
            0.5 * m * np.log(self.alpha)
            + 0.5 * n * np.log(self.beta)
            - energy
            - 0.5 * logdet
            - 0.5 * n * np.log(2.0 * np.pi))
        return self

    def _check_fitted(self):
        if self.posterior_mean_ is None:
            raise ValueError("model is not fitted yet; call fit first")

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be 2-dimensional, got shape %s" % (X.shape,))
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "X has %d features but model expects %d"
                % (X.shape[1], self.n_features_in_))
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        return X

    def predict(self, X, return_std: bool = False):
        """Predictive mean, optionally with predictive standard deviation.

        Predictive variance is ``1/beta + x^T S_N x``: observation noise
        plus posterior uncertainty about the weights.
        """
        self._check_fitted()
        X = self._check_X(X)
        Xa = self._augment(X)
        mean = Xa @ self.posterior_mean_
        if not return_std:
            return mean
        var = 1.0 / self.beta + np.einsum(
            "ij,jk,ik->i", Xa, self.posterior_cov_, Xa)
        return mean, np.sqrt(np.maximum(var, 0.0))

    def score(self, X, y):
        """R^2 of the predictive mean."""
        y = np.asarray(y, dtype=float)
        pred = self.predict(X)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot == 0:
            raise ValueError("cannot compute R^2: y has zero variance")
        return 1.0 - ss_res / ss_tot
