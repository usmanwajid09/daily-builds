"""Elastic Net regression with K-fold cross-validation, via coordinate descent.

Minimises ``(1/2n)||y - Xw||^2 + alpha*l1_ratio*||w||_1 +
0.5*alpha*(1-l1_ratio)*||w||_2^2`` on internally standardised features.
``alpha`` (and optionally ``l1_ratio``, if a grid is given) is chosen by
K-fold CV on mean squared error, then the model is refit on all data.
Coefficients are reported on the original feature scale.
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


def _soft_threshold(value, threshold):
    return np.sign(value) * max(abs(value) - threshold, 0.0)


def _coordinate_descent(Xs, yc, alpha, l1_ratio, max_iter, tol, w=None):
    """Fit on standardised Xs / centred yc; returns (w, n_iter)."""
    n, p = Xs.shape
    w = np.zeros(p) if w is None else w.copy()
    residual = yc - Xs @ w
    col_sq = np.sum(Xs ** 2, axis=0) / n
    for iteration in range(1, max_iter + 1):
        max_change = 0.0
        for j in range(p):
            if col_sq[j] == 0:
                continue
            rho = Xs[:, j] @ (residual + Xs[:, j] * w[j]) / n
            denom = col_sq[j] + alpha * (1.0 - l1_ratio)
            new_w = _soft_threshold(rho, alpha * l1_ratio) / denom
            if new_w != w[j]:
                residual += Xs[:, j] * (w[j] - new_w)
                max_change = max(max_change, abs(new_w - w[j]))
                w[j] = new_w
        if max_change < tol:
            return w, iteration
    return w, max_iter


class ElasticNetCV:
    """Elastic Net with cross-validated regularisation strength.

    Parameters
    ----------
    alphas : array-like or None
        Candidate alpha values (all > 0); default is 20 log-spaced values
        from 1e-3 to 10.
    l1_ratio : float or sequence of float
        Mixing parameter in [0, 1] (1 = Lasso, 0 = Ridge).  A sequence
        is cross-validated as a grid alongside ``alphas``.
    cv : int
        Number of CV folds (>= 2, <= n_samples).
    shuffle, random_state : fold shuffling controls.
    max_iter, tol : coordinate-descent controls.

    Attributes
    ----------
    coef_, intercept_ : coefficients on the original scale.
    best_alpha_, best_l1_ratio_ : CV winners.
    cv_results_ : dict with ``alphas``, ``l1_ratios`` and ``mean_mse``
        (shape (len(l1_ratios), len(alphas))).
    n_iter_ : coordinate-descent sweeps in the final refit.
    """

    def __init__(self, alphas=None, l1_ratio=0.5, cv=5, shuffle=True,
                 random_state=0, max_iter=1000, tol=1e-6):
        if alphas is None:
            alphas = np.logspace(-3, 1, 20)
        alphas = np.asarray(alphas, dtype=float)
        if alphas.ndim != 1 or len(alphas) == 0 or np.any(alphas <= 0) \
                or not np.all(np.isfinite(alphas)):
            raise ValueError("alphas must be a non-empty 1D array of positive values")
        ratios = np.atleast_1d(np.asarray(l1_ratio, dtype=float))
        if ratios.ndim != 1 or len(ratios) == 0 or np.any((ratios < 0) | (ratios > 1)):
            raise ValueError("l1_ratio must be a value or sequence in [0, 1]")
        if int(cv) < 2:
            raise ValueError("cv must be >= 2")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        if tol <= 0:
            raise ValueError("tol must be > 0")
        self.alphas = alphas
        self.l1_ratios = ratios
        self.cv = int(cv)
        self.shuffle = bool(shuffle)
        self.random_state = random_state
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def _folds(self, n):
        indices = np.arange(n)
        if self.shuffle:
            np.random.default_rng(self.random_state).shuffle(indices)
        return np.array_split(indices, self.cv)

    def fit(self, X, y):
        X = _validate_X(X)
        y = _validate_y(y, len(X))
        n, p = X.shape
        if self.cv > n:
            raise ValueError(f"cv={self.cv} exceeds n_samples={n}")
        self.n_features_in_ = p
        folds = self._folds(n)
        # Descending alphas allow warm starts along the path.
        alpha_order = np.argsort(-self.alphas)
        sorted_alphas = self.alphas[alpha_order]
        mse = np.zeros((len(self.l1_ratios), len(self.alphas)))

        for test_idx in folds:
            train_mask = np.ones(n, dtype=bool)
            train_mask[test_idx] = False
            X_tr, y_tr = X[train_mask], y[train_mask]
            mean, scale = X_tr.mean(axis=0), X_tr.std(axis=0)
            scale = np.where(scale == 0, 1.0, scale)
            Xs_tr = (X_tr - mean) / scale
            Xs_te = (X[test_idx] - mean) / scale
            y_mean = y_tr.mean()
            for r, ratio in enumerate(self.l1_ratios):
                w = None
                for a_idx, alpha in zip(alpha_order, sorted_alphas):
                    w, _ = _coordinate_descent(
                        Xs_tr, y_tr - y_mean, alpha, ratio,
                        self.max_iter, self.tol, w)
                    pred = Xs_te @ w + y_mean
                    mse[r, a_idx] += np.mean((y[test_idx] - pred) ** 2) / self.cv

        best_r, best_a = np.unravel_index(np.argmin(mse), mse.shape)
        self.best_l1_ratio_ = float(self.l1_ratios[best_r])
        self.best_alpha_ = float(self.alphas[best_a])
        self.cv_results_ = {
            "alphas": self.alphas.copy(),
            "l1_ratios": self.l1_ratios.copy(),
            "mean_mse": mse,
        }

        mean, scale = X.mean(axis=0), X.std(axis=0)
        scale = np.where(scale == 0, 1.0, scale)
        w, self.n_iter_ = _coordinate_descent(
            (X - mean) / scale, y - y.mean(), self.best_alpha_,
            self.best_l1_ratio_, self.max_iter, self.tol)
        self.coef_ = w / scale
        self.intercept_ = float(y.mean() - mean @ self.coef_)
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("ElasticNetCV is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        """R^2 of the predictions against y."""
        y = _validate_y(y, len(_validate_X(X)))
        pred = self.predict(X)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1.0 - ss_res / ss_tot
