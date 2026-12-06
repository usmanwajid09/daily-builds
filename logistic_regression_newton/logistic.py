"""Binary logistic regression trained with Newton's method (IRLS).

Each iteration solves the Newton system ``H @ step = gradient`` where
``H`` is the Hessian of the regularised log-loss, instead of taking a
small gradient step. That gives quadratic convergence: a handful of
iterations instead of hundreds or thousands of gradient-descent epochs.
Only numpy and the standard library are used.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    # Clip to avoid overflow in exp for very large |z|.
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegressionNewton:
    """Binary logistic regression trained by Newton's method / IRLS.

    Parameters
    ----------
    C : float
        Inverse L2 regularisation strength; larger C means less
        regularisation. Must be > 0.
    max_iter : int
        Maximum number of Newton iterations.
    tol : float
        Stop when the largest absolute Newton step falls below this.
    fit_intercept : bool
        Whether to fit an intercept. The intercept is never regularised.

    Attributes
    ----------
    coef_ : np.ndarray of shape (n_features,)
        Learned feature weights.
    intercept_ : float
        Learned intercept (0.0 when ``fit_intercept`` is False).
    n_iter_ : int
        Number of Newton iterations actually run.
    converged_ : bool
        True when the Newton step fell below ``tol`` before ``max_iter``.
    classes_ : np.ndarray of shape (2,)
        The two distinct labels seen in ``fit``, in sorted order.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 100,
                 tol: float = 1e-6, fit_intercept: bool = True):
        if C <= 0:
            raise ValueError("C must be positive, got %r" % (C,))
        if isinstance(max_iter, bool) or not isinstance(max_iter, int):
            raise ValueError("max_iter must be an integer, got %r" % (max_iter,))
        if max_iter < 1:
            raise ValueError("max_iter must be >= 1, got %r" % (max_iter,))
        if tol <= 0:
            raise ValueError("tol must be positive, got %r" % (tol,))
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionNewton":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(
                "X must be a 2D array of shape (n_samples, n_features), "
                "got %dD" % X.ndim
            )
        if X.shape[0] < 2:
            raise ValueError(
                "need at least 2 samples to fit, got %d" % X.shape[0]
            )
        if y.ndim != 1:
            raise ValueError("y must be a 1D array of labels, got %dD" % y.ndim)
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "X and y must have the same number of samples, got %d and %d"
                % (X.shape[0], y.shape[0])
            )
        if not np.isfinite(X).all():
            raise ValueError("X must not contain NaN or infinite values")
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(
                "logistic regression needs exactly 2 classes, got %d"
                % len(classes)
            )
        self.classes_ = classes
        y_bin = (y == classes[1]).astype(float)

        n_samples, n_features = X.shape
        lam = 1.0 / self.C  # L2 penalty strength on the weights only
        w = np.zeros(n_features)
        b = 0.0
        converged = False
        n_iter = 0
        for it in range(1, self.max_iter + 1):
            n_iter = it
            p = _sigmoid(X @ w + b)
            resid = p - y_bin
            grad_w = X.T @ resid + lam * w
            weights = p * (1.0 - p)  # diagonal of W
            H = (X * weights[:, None]).T @ X + lam * np.eye(n_features)
            if self.fit_intercept:
                grad_b = float(resid.sum())
                cross = X.T @ weights  # X^T W 1
                H_bb = float(weights.sum())
                # Augmented Newton system over (w, b); b is unpenalised.
                H_full = np.empty((n_features + 1, n_features + 1))
                H_full[:n_features, :n_features] = H
                H_full[:n_features, n_features] = cross
                H_full[n_features, :n_features] = cross
                H_full[n_features, n_features] = H_bb
                grad_full = np.concatenate([grad_w, [grad_b]])
                step = self._solve(H_full, grad_full)
                step_w, step_b = step[:n_features], float(step[n_features])
            else:
                step_w = self._solve(H, grad_w)
                step_b = 0.0
            w = w - step_w
            b = b - step_b
            if max(float(np.max(np.abs(step_w))), abs(step_b)) < self.tol:
                converged = True
                break
        self.coef_ = w
        self.intercept_ = float(b) if self.fit_intercept else 0.0
        self.n_iter_ = n_iter
        self.converged_ = converged
        return self

    @staticmethod
    def _solve(H: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """Solve ``H @ step = grad``; fall back to least squares if singular."""
        try:
            return np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(H, grad, rcond=None)
            return step

    def _check_fitted(self):
        if self.coef_ is None or self.intercept_ is None or self.classes_ is None:
            raise RuntimeError("Model is not fitted yet - call fit() first")

    def _validate_predict_X(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(
                "X must be a 2D array of shape (n_samples, n_features), "
                "got %dD" % X.ndim
            )
        if X.shape[1] != self.coef_.shape[0]:
            raise ValueError(
                "X has %d features, expected %d"
                % (X.shape[1], self.coef_.shape[0])
            )
        if not np.isfinite(X).all():
            raise ValueError("X must not contain NaN or infinite values")
        return X

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of each class; columns follow ``classes_`` order."""
        X = self._validate_predict_X(X)
        p = _sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = self._validate_predict_X(X)
        p = _sigmoid(X @ self.coef_ + self.intercept_)
        return self.classes_[(p >= 0.5).astype(int)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy of ``predict`` against ``y``."""
        return float(np.mean(self.predict(X) == np.asarray(y)))
