"""Kernel ridge classification with one-vs-rest targets.

Kernel ridge regression solves a regularised least-squares problem in a
kernel feature space.  For classification we regress onto +1/-1 one-vs-rest
target vectors (one column per class) and predict the class whose score is
largest.  With an RBF kernel this gives a smooth, non-linear decision
boundary while training stays a single linear solve:

    dual = (K + alpha * I)^-1 Y,     scores(X) = K(X, X_train) @ dual

where ``K`` is the training Gram matrix and ``alpha`` controls how strongly
the solution is shrunk towards zero (larger = smoother / more regularised).
"""
import numpy as np


def _validate_X(X, name="X"):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got {X.ndim}-D")
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"{name} must have at least one sample and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} must contain only finite values")
    return X


class KernelRidgeClassifier:
    """One-vs-rest kernel ridge classifier (RBF or linear kernel).

    Parameters
    ----------
    alpha : float, default=1.0
        Ridge regularisation strength; must be positive.
    kernel : {'rbf', 'linear'}, default='rbf'
        Kernel function to use.
    gamma : float or None, default=None
        RBF bandwidth in ``exp(-gamma * ||x - z||^2)``.  When ``None`` it
        defaults to ``1 / n_features`` at fit time.  Ignored for 'linear'.
    """

    def __init__(self, alpha=1.0, kernel="rbf", gamma=None):
        if not np.isscalar(alpha) or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"alpha must be a positive number, got {alpha!r}")
        if kernel not in ("rbf", "linear"):
            raise ValueError(f"kernel must be 'rbf' or 'linear', got {kernel!r}")
        if gamma is not None and (
            not np.isscalar(gamma) or not np.isfinite(gamma) or gamma <= 0
        ):
            raise ValueError(f"gamma must be positive or None, got {gamma!r}")
        self.alpha = float(alpha)
        self.kernel = kernel
        self.gamma = None if gamma is None else float(gamma)

    def _kernel(self, A, B):
        if self.kernel == "linear":
            return A @ B.T
        sq_a = np.sum(A ** 2, axis=1)[:, None]
        sq_b = np.sum(B ** 2, axis=1)[None, :]
        dist2 = np.maximum(sq_a + sq_b - 2.0 * (A @ B.T), 0.0)
        return np.exp(-self.gamma_ * dist2)

    def fit(self, X, y):
        """Fit on ``X`` (n_samples, n_features) and labels ``y``."""
        X = _validate_X(X)
        y = np.asarray(y)
        if y.ndim != 1:
            raise ValueError(f"y must be a 1-D array, got {y.ndim}-D")
        if y.shape[0] != X.shape[0]:
            raise ValueError(
                f"X and y have inconsistent lengths: {X.shape[0]} vs {y.shape[0]}"
            )
        classes = np.unique(y)
        if classes.size < 2:
            raise ValueError("y must contain at least two distinct classes")
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.gamma_ = self.gamma if self.gamma is not None else 1.0 / X.shape[1]
        self.X_train_ = X
        # +1 for the owning class, -1 for every other class.
        Y = -np.ones((X.shape[0], classes.size))
        for j, c in enumerate(classes):
            Y[y == c, j] = 1.0
        K = self._kernel(X, X)
        system = K + self.alpha * np.eye(X.shape[0])
        try:
            self.dual_coef_ = np.linalg.solve(system, Y)
        except np.linalg.LinAlgError as exc:  # pragma: no cover - alpha>0 guards
            raise ValueError("kernel system is singular; increase alpha") from exc
        return self

    def _check_fitted(self, X):
        if not hasattr(self, "dual_coef_"):
            raise ValueError("KernelRidgeClassifier is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}"
            )
        return X

    def predict_scores(self, X):
        """Return one-vs-rest scores, shape (n_samples, n_classes)."""
        X = self._check_fitted(X)
        return self._kernel(X, self.X_train_) @ self.dual_coef_

    def predict(self, X):
        """Predict the class label with the highest score for each row."""
        scores = self.predict_scores(X)
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X, y):
        """Return mean accuracy on ``X``, ``y``."""
        y = np.asarray(y)
        preds = self.predict(X)
        if y.shape[0] != preds.shape[0]:
            raise ValueError(
                f"X and y have inconsistent lengths: {preds.shape[0]} vs {y.shape[0]}"
            )
        return float(np.mean(preds == y))
