"""Tweedie GLM regressor fitted by IRLS (Fisher scoring).

The Tweedie family has variance ``Var(y) = phi * mu**power``:
power 0 = Gaussian, 1 = Poisson (excluded here), 1<p<2 = compound
Poisson, 2 = Gamma, 3 = inverse Gaussian.  For power > 0 a log link
``mu = exp(X beta)`` keeps predictions strictly positive; power 0 uses
the identity link (plain least squares).  A small ridge penalty
(``alpha``, intercept unpenalised) keeps IRLS stable.  Features are
standardised internally; coefficients are on the original scale.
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


def tweedie_deviance(y, mu, power):
    """Mean unit deviance of the Tweedie family (power != 1)."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if np.any(mu <= 0) and power != 0:
        raise ValueError("mu must be positive for power != 0")
    if power == 0:
        return float(np.mean((y - mu) ** 2))
    if power == 2:   # Gamma
        if np.any(y <= 0):
            raise ValueError("Gamma deviance needs y > 0")
        return float(2.0 * np.mean(-np.log(y / mu) + (y - mu) / mu))
    p = power
    # General form; y=0 term of y**(2-p) vanishes for p < 2.
    y_term = np.where(y > 0, y ** (2 - p), 0.0) / ((1 - p) * (2 - p))
    return float(2.0 * np.mean(y_term - y * mu ** (1 - p) / (1 - p)
                               + mu ** (2 - p) / (2 - p)))


class TweedieRegressor:
    def __init__(self, power=2.0, alpha=1e-4, max_iter=100, tol=1e-8):
        if not (0.0 <= power <= 3.0):
            raise ValueError("power must be between 0 and 3")
        if power == 1.0:
            raise ValueError("power=1 (Poisson) is not supported; "
                             "use 0, a value in (1, 2), 2 or 3")
        if alpha < 0:
            raise ValueError("alpha (ridge strength) must be >= 0")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        if tol <= 0:
            raise ValueError("tol must be positive")
        self.power, self.alpha = float(power), float(alpha)
        self.max_iter, self.tol = int(max_iter), float(tol)

    def fit(self, X, y):
        X = _validate_X(X)
        y = _validate_y(y, len(X))
        if self.power > 0 and np.any(y < 0):
            raise ValueError("y must be >= 0 for power > 0")
        if self.power >= 2 and np.any(y <= 0):
            raise ValueError("y must be > 0 for power >= 2 (Gamma / inverse Gaussian)")
        if self.power > 0 and y.mean() <= 0:
            raise ValueError("y must have a positive mean for power > 0")
        self.n_features_in_ = X.shape[1]
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        Xs = (X - self.mean_) / self.scale_
        design = np.column_stack([np.ones(len(X)), Xs])
        beta = np.zeros(design.shape[1])
        beta[0] = np.log(y.mean()) if self.power > 0 else y.mean()
        penalty = self.alpha * np.eye(design.shape[1])
        penalty[0, 0] = 0.0
        self.deviance_history_ = []
        for it in range(self.max_iter):
            eta = design @ beta
            if self.power == 0:
                mu, weights, z = eta, np.ones(len(y)), y.copy()
            else:
                eta = np.clip(eta, -30.0, 30.0)
                mu = np.exp(eta)
                weights = mu ** (2.0 - self.power)     # (dmu/deta)^2 / Var
                z = eta + (y - mu) / mu
            XtW = design.T * weights
            lhs = XtW @ design + penalty
            rhs = XtW @ z
            try:
                beta_new = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                beta_new = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            mu_new = (design @ beta_new if self.power == 0
                      else np.exp(np.clip(design @ beta_new, -30.0, 30.0)))
            if self.power == 0 or np.all(mu_new > 0):
                try:
                    self.deviance_history_.append(
                        tweedie_deviance(y, mu_new, self.power))
                except ValueError:
                    pass
            step = np.max(np.abs(beta_new - beta))
            beta = beta_new
            if step < self.tol:
                break
        self.n_iter_ = it + 1
        w = beta[1:]
        self.coef_ = w / self.scale_
        self.intercept_ = float(beta[0] - np.sum(self.mean_ / self.scale_ * w))
        self.deviance_ = tweedie_deviance(y, self.predict(X), self.power) \
            if self.power == 0 or np.all(y > 0) or self.power < 2 else np.nan
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("TweedieRegressor is not fitted yet; call fit(X, y) first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        eta = X @ self.coef_ + self.intercept_
        return eta if self.power == 0 else np.exp(np.clip(eta, -30.0, 30.0))

    def score(self, X, y):
        y = _validate_y(y, len(np.asarray(X)))
        ss_res = float(np.sum((y - self.predict(X)) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            raise ValueError("R^2 is undefined when y is constant")
        return 1.0 - ss_res / ss_tot
