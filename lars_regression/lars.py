"""Least Angle Regression (LARS), Efron et al. (2004).

LARS builds the whole piecewise-linear coefficient path: start at zero,
add the predictor most correlated with the residual, then move its
coefficient until another predictor becomes equally correlated, add it,
and continue in the equiangular direction of the active set.  This is
the plain LARS path (no Lasso sign-drop step).  Predictors are centred
and scaled to unit length internally, as in the original paper.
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


class LARSRegressor:
    """LARS path regressor.

    Parameters
    ----------
    n_nonzero_coefs : int or None
        Stop after this many predictors have entered the active set
        (default: all of them, i.e. the path ends at OLS).
    eps : float
        Correlations below ``eps`` are treated as zero and stop the path.
    """

    def __init__(self, n_nonzero_coefs=None, eps=1e-12):
        if n_nonzero_coefs is not None and int(n_nonzero_coefs) < 1:
            raise ValueError("n_nonzero_coefs must be >= 1 or None")
        if eps < 0:
            raise ValueError("eps must be >= 0")
        self.n_nonzero_coefs = (None if n_nonzero_coefs is None
                                else int(n_nonzero_coefs))
        self.eps = float(eps)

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
        self.column_norms_ = np.where(norms == 0, 1.0, norms)
        Xn = Xc / self.column_norms_          # unit-length predictors
        max_steps = p if self.n_nonzero_coefs is None else min(
            self.n_nonzero_coefs, p)

        beta = np.zeros(p)                    # coefficients for Xn
        mu = np.zeros(n)                      # current fit (centred y)
        active = []
        coef_path = [beta / self.column_norms_]
        alphas = [float(np.max(np.abs(Xn.T @ yc))) if p else 0.0]

        for _ in range(max_steps):
            corr = Xn.T @ (yc - mu)
            inactive = [j for j in range(p) if j not in active]
            if not inactive:
                break
            j_best = max(inactive, key=lambda j: abs(corr[j]))
            if abs(corr[j_best]) <= self.eps:
                break
            active.append(j_best)
            signs = np.sign(corr[active])
            signs[signs == 0] = 1.0
            Xa = Xn[:, active] * signs
            gram_inv = np.linalg.pinv(Xa.T @ Xa)
            ones = np.ones(len(active))
            denom = float(ones @ gram_inv @ ones)
            if denom <= 0:
                break
            a_a = 1.0 / np.sqrt(denom)        # equiangular constant
            w = a_a * (gram_inv @ ones)
            u = Xa @ w                        # equiangular vector
            a_vec = Xn.T @ u
            c_max = float(np.max(np.abs(corr[active])))
            # Step until the next predictor ties in |correlation|.
            gamma = c_max / a_a               # step to OLS on active set
            for j in range(p):
                if j in active:
                    continue
                for num, den in ((c_max - corr[j], a_a - a_vec[j]),
                                 (c_max + corr[j], a_a + a_vec[j])):
                    if den > 1e-14:
                        cand = num / den
                        if 1e-14 < cand < gamma:
                            gamma = cand
            mu = mu + gamma * u
            beta[active] += gamma * signs * w
            coef_path.append(beta / self.column_norms_)
            alphas.append(float(np.max(np.abs(Xn.T @ (yc - mu)))))

        self.active_set_ = np.array(active, dtype=int)
        self.coef_path_ = np.array(coef_path).T      # (p, n_steps + 1)
        self.alphas_ = np.array(alphas)
        self.coef_ = self.coef_path_[:, -1].copy()
        self.intercept_ = float(self.y_mean_ - self.x_mean_ @ self.coef_)
        self.n_iter_ = len(active)
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("LARSRegressor is not fitted yet; call fit(X, y) first")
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
