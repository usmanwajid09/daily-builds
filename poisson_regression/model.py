"""Poisson regression (Generalised Linear Model) from scratch.

Models count data: ``y_i ~ Poisson(mu_i)`` with a log link,
``log(mu_i) = x_i . beta + log(exposure_i)``. Fitted by iteratively
reweighted least squares (IRLS / Fisher scoring) with a small ridge
penalty for stability.
"""
import numpy as np


class PoissonRegressor:
    """Poisson GLM with log link, fitted by IRLS.

    Parameters
    ----------
    max_iter : int
        Maximum IRLS iterations.
    tol : float
        Convergence tolerance on the change in coefficients.
    alpha : float
        Ridge penalty (>= 0) applied to the non-intercept coefficients.
    fit_intercept : bool
        Whether to include an intercept term.
    """

    def __init__(self, max_iter=100, tol=1e-8, alpha=1e-8,
                 fit_intercept=True):
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
        if tol <= 0:
            raise ValueError(f"tol must be > 0, got {tol!r}")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha!r}")
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)
        self.coef_ = None
        self.intercept_ = 0.0
        self.n_iter_ = 0
        self.deviance_ = None

    @staticmethod
    def _validate(X, y=None, exposure=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        if y is not None:
            y = np.asarray(y, dtype=float)
            if y.ndim != 1 or y.shape[0] != X.shape[0]:
                raise ValueError(
                    f"y must be 1-D with {X.shape[0]} entries, got shape "
                    f"{y.shape}")
            if np.any(y < 0):
                raise ValueError("Poisson counts y must be >= 0")
            if not np.all(np.isfinite(y)):
                raise ValueError("y must contain only finite values")
            if not np.allclose(y, np.round(y)):
                raise ValueError("Poisson counts y must be integers, "
                                 "got non-integer values")
        if exposure is not None:
            exposure = np.asarray(exposure, dtype=float)
            if exposure.ndim != 1 or exposure.shape[0] != X.shape[0]:
                raise ValueError(
                    f"exposure must be 1-D with {X.shape[0]} entries, got "
                    f"shape {exposure.shape}")
            if np.any(exposure <= 0):
                raise ValueError("exposure must be > 0 for every sample")
        return X, y, exposure

    def _design(self, X):
        if self.fit_intercept:
            return np.column_stack([np.ones(X.shape[0]), X])
        return X

    def fit(self, X, y, exposure=None):
        X, y, exposure = self._validate(X, y, exposure)
        n, p = X.shape
        if n < 2:
            raise ValueError("need at least 2 samples to fit")
        if np.all(y == 0):
            raise ValueError("y is all zeros; Poisson mean is not "
                             "identifiable")
        offset = np.log(exposure) if exposure is not None else np.zeros(n)
        Xd = self._design(X)
        # Start from the log of the mean count (with offset removed).
        beta = np.zeros(Xd.shape[1])
        if self.fit_intercept:
            beta[0] = np.log(max(y.mean(), 1e-6))
        penalty = np.eye(Xd.shape[1]) * self.alpha
        if self.fit_intercept:
            penalty[0, 0] = 0.0
        for it in range(1, self.max_iter + 1):
            eta = Xd @ beta + offset
            eta = np.clip(eta, -30, 30)  # keep exp() finite
            mu = np.exp(eta)
            mu = np.maximum(mu, 1e-10)
            # IRLS step: solve (X' W X + P) beta_new = X' W z + P beta_old
            # with W = diag(mu), z = eta + (y - mu)/mu - offset.
            W = mu
            z = eta + (y - mu) / mu - offset
            XtW = Xd.T * W
            lhs = XtW @ Xd + penalty
            rhs = XtW @ z
            try:
                beta_new = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError as exc:
                raise ValueError("IRLS failed: design matrix is singular; "
                                 "try removing collinear features or raising "
                                 "alpha") from exc
            change = float(np.max(np.abs(beta_new - beta)))
            beta = beta_new
            self.n_iter_ = it
            if change < self.tol:
                break
        if self.fit_intercept:
            self.intercept_ = float(beta[0])
            self.coef_ = beta[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coef_ = beta.copy()
        self.deviance_ = float(self.deviance(X, y, exposure))
        return self

    def _linear_predictor(self, X, exposure):
        if self.coef_ is None:
            raise ValueError("model is not fitted yet; call fit() first")
        X, _, exposure = self._validate(X, exposure=exposure)
        eta = X @ self.coef_ + self.intercept_
        if exposure is not None:
            eta = eta + np.log(exposure)
        return np.clip(eta, -30, 30)

    def predict(self, X, exposure=None):
        """Predicted expected counts mu."""
        return np.exp(self._linear_predictor(X, exposure))

    def predict_rate(self, X):
        """Predicted rate per unit exposure (mu with exposure = 1)."""
        return np.exp(self._linear_predictor(X, None))

    def deviance(self, X, y, exposure=None):
        """Poisson deviance: 2 * sum(y log(y/mu) - (y - mu))."""
        X, y, exposure = self._validate(X, y, exposure)
        mu = self.predict(X, exposure)
        mu = np.maximum(mu, 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu)
        return float(2.0 * np.sum(terms))

    def score(self, X, y, exposure=None):
        """Pseudo R^2 = 1 - deviance / null deviance (intercept-only)."""
        dev = self.deviance(X, y, exposure)
        X, y, exposure = self._validate(X, y, exposure)
        if exposure is None:
            null_mu = np.full_like(y, y.mean(), dtype=float)
        else:
            null_mu = y.sum() / exposure.sum() * exposure
        null_mu = np.maximum(null_mu, 1e-12)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(y > 0, y * np.log(y / null_mu), 0.0) - (y - null_mu)
        null_dev = float(2.0 * np.sum(terms))
        if null_dev == 0:
            return 1.0 if dev == 0 else 0.0
        return float(1.0 - dev / null_dev)
