"""Support-vector classifier trained with Platt's SMO algorithm.

Unlike ``svm_from_scratch`` (SGD on the primal hinge loss), this module
solves the dual problem by sequential minimal optimization: at each step
it picks a pair of Lagrange multipliers and solves their 2-variable
sub-problem analytically, using an error cache to pick the second
multiplier. Supports linear and RBF kernels, so it can separate data
that is not linearly separable in the original feature space.
"""
from __future__ import annotations

import numpy as np


class SMOSVM:
    """Binary SVM classifier trained with the SMO algorithm.

    Parameters
    ----------
    kernel : {"linear", "rbf"}
        Kernel to use.
    C : float
        Regularisation strength: larger values penalise margin violations
        more heavily. Must be positive.
    tol : float
        Numerical tolerance for the KKT conditions. Must be positive.
    max_passes : int
        Number of consecutive full passes over the training data with no
        multiplier change after which training stops. Must be at least 1.
    gamma : {"scale", "auto"} or float
        Kernel coefficient for the RBF kernel. ``"scale"`` means
        ``1 / (n_features * X.var())`` and ``"auto"`` means
        ``1 / n_features``. Ignored for the linear kernel.
    """

    def __init__(self, kernel: str = "rbf", C: float = 1.0, tol: float = 1e-3,
                 max_passes: int = 10, gamma="scale"):
        if kernel not in ("linear", "rbf"):
            raise ValueError(
                f'kernel must be "linear" or "rbf", got {kernel!r}'
            )
        if not isinstance(C, (int, float)) or isinstance(C, bool) or C <= 0:
            raise ValueError("C must be a positive number")
        if not isinstance(tol, (int, float)) or isinstance(tol, bool) or tol <= 0:
            raise ValueError("tol must be a positive number")
        if not isinstance(max_passes, int) or isinstance(max_passes, bool) \
                or max_passes < 1:
            raise ValueError("max_passes must be an integer of at least 1")
        if isinstance(gamma, str):
            if gamma not in ("scale", "auto"):
                raise ValueError(
                    'gamma must be "scale", "auto", or a positive float, '
                    f"got {gamma!r}"
                )
        elif isinstance(gamma, bool) or not isinstance(gamma, (int, float)) \
                or gamma <= 0:
            raise ValueError(
                'gamma must be "scale", "auto", or a positive float, '
                f"got {gamma!r}"
            )
        self.kernel = kernel
        self.C = float(C)
        self.tol = float(tol)
        self.max_passes = max_passes
        self.gamma = gamma
        self.classes_ = None
        self.support_vectors_ = None
        self.support_vector_labels_ = None
        self.alphas_ = None
        self.n_support_ = None
        self.intercept_ = None
        self._support_alpha_labels = None  # signed labels of support vectors
        self._gamma_value = None
        self._X_train = None

    # -- public API -----------------------------------------------------
    def fit(self, X, y):
        """Fit the SVM on training data ``X`` with labels ``y``."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(
                "X must be a 2D array of shape (n_samples, n_features), "
                f"got {X.ndim}D"
            )
        if X.shape[0] < 2:
            raise ValueError(
                "X must contain at least 2 samples, got "
                f"{X.shape[0]}"
            )
        if y.ndim != 1:
            raise ValueError("y must be a 1D array of labels")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                "X and y must have the same number of samples: "
                f"got {X.shape[0]} and {y.shape[0]}"
            )
        if not np.isfinite(X).all():
            raise ValueError("X must not contain NaN or infinite values")
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                "SMOSVM is a binary classifier: y must contain exactly "
                f"2 classes, got {len(self.classes_)}"
            )
        y_signed = np.where(y == self.classes_[0], -1.0, 1.0)
        n_samples, n_features = X.shape

        if self.kernel == "rbf":
            if self.gamma == "scale":
                var = X.var()
                self._gamma_value = 1.0 / (n_features * var) if var > 0 else 1.0
            elif self.gamma == "auto":
                self._gamma_value = 1.0 / n_features
            else:
                self._gamma_value = float(self.gamma)
        else:
            self._gamma_value = None

        K = self._kernel_matrix(X, X)
        alphas = np.zeros(n_samples)
        b = 0.0
        # Error cache: E[i] = f(x_i) - y_i, initially f = 0 so E = -y.
        errors = -y_signed.copy()

        passes = 0
        while passes < self.max_passes:
            num_changed = 0
            for i in range(n_samples):
                if not self._violates_kkt(alphas[i], y_signed[i], errors[i]):
                    continue
                # Second multiplier: maximise |E_i - E_j| over the cache.
                order = np.argsort(-np.abs(errors[i] - errors))
                changed = False
                for j in order:
                    if j == i:
                        continue
                    b_holder = [b]
                    if self._take_step(i, int(j), K, alphas, y_signed,
                                       errors, b_holder=b_holder):
                        b = b_holder[0]
                        num_changed += 1
                        changed = True
                        break
                if changed:
                    continue
            if num_changed == 0:
                passes += 1
            else:
                passes = 0

        self._X_train = X
        support_idx = np.where(alphas > 1e-8)[0]
        self.support_vectors_ = X[support_idx]
        self.support_vector_labels_ = y[support_idx]
        self.alphas_ = alphas[support_idx]
        self._support_alpha_labels = y_signed[support_idx]
        self.n_support_ = int(len(support_idx))
        self.intercept_ = float(b)
        return self

    def decision_function(self, X):
        """Signed distance to the separating hyperplane in kernel space."""
        self._check_fitted()
        X = self._check_X(X)
        K = self._kernel_matrix(X, self.support_vectors_)
        scores = K @ (self.alphas_ * self._support_alpha_labels)
        return scores + self.intercept_

    def predict(self, X):
        """Predict the original class labels for ``X``."""
        scores = self.decision_function(X)
        return np.where(scores >= 0, self.classes_[1], self.classes_[0])

    def score(self, X, y):
        """Mean accuracy of predictions on ``X`` against true labels ``y``."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # -- SMO internals --------------------------------------------------
    def _violates_kkt(self, alpha, y_i, E_i):
        if y_i * E_i < -self.tol and alpha < self.C:
            return True
        if y_i * E_i > self.tol and alpha > 0:
            return True
        return False

    def _take_step(self, i, j, K, alphas, y, errors, b_holder):
        """Try the analytic SMO update for the pair (i, j).

        Returns True if either multiplier changed, False otherwise.
        ``b_holder`` is a one-element list carrying the current intercept
        so the updated value can be returned to the caller.
        """
        b = b_holder[0]
        alpha_i_old, alpha_j_old = alphas[i], alphas[j]
        y_i, y_j = y[i], y[j]
        E_i, E_j = errors[i], errors[j]

        if y_i != y_j:
            L = max(0.0, alpha_j_old - alpha_i_old)
            H = min(self.C, self.C + alpha_j_old - alpha_i_old)
        else:
            L = max(0.0, alpha_i_old + alpha_j_old - self.C)
            H = min(self.C, alpha_i_old + alpha_j_old)
        if L == H:
            return False

        eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
        if eta >= 0:
            return False

        alpha_j_new = alpha_j_old - y_j * (E_i - E_j) / eta
        alpha_j_new = min(H, max(L, alpha_j_new))
        if abs(alpha_j_new - alpha_j_old) < 1e-5:
            return False
        alpha_i_new = alpha_i_old + y_i * y_j * (alpha_j_old - alpha_j_new)

        b1 = (b - E_i - y_i * (alpha_i_new - alpha_i_old) * K[i, i]
              - y_j * (alpha_j_new - alpha_j_old) * K[i, j])
        b2 = (b - E_j - y_i * (alpha_i_new - alpha_i_old) * K[i, j]
              - y_j * (alpha_j_new - alpha_j_old) * K[j, j])
        if 0 < alpha_i_new < self.C:
            b_new = b1
        elif 0 < alpha_j_new < self.C:
            b_new = b2
        else:
            b_new = 0.5 * (b1 + b2)

        # Update the error cache: f(x_k) changes by
        # y_i*d_alpha_i*K[i,k] + y_j*d_alpha_j*K[j,k] + (b_new - b).
        d_alpha_i = alpha_i_new - alpha_i_old
        d_alpha_j = alpha_j_new - alpha_j_old
        errors += (y_i * d_alpha_i * K[i, :]
                   + y_j * d_alpha_j * K[j, :]
                   + (b_new - b))
        alphas[i] = alpha_i_new
        alphas[j] = alpha_j_new
        b_holder[0] = b_new
        return True

    def _kernel_matrix(self, A, B):
        if self.kernel == "linear":
            return A @ B.T
        # RBF: exp(-gamma * ||a - b||^2)
        sq_a = np.sum(A ** 2, axis=1, keepdims=True)
        sq_b = np.sum(B ** 2, axis=1, keepdims=True).T
        sq_dist = np.maximum(sq_a + sq_b - 2.0 * (A @ B.T), 0.0)
        return np.exp(-self._gamma_value * sq_dist)

    # -- checks ---------------------------------------------------------
    def _check_fitted(self):
        if self.classes_ is None or self.support_vectors_ is None:
            raise RuntimeError("Model is not fitted yet - call fit() first")

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError("X must be a 1D or 2D array")
        if X.shape[1] != self.support_vectors_.shape[1]:
            raise ValueError(
                "X has %d features, expected %d"
                % (X.shape[1], self.support_vectors_.shape[1])
            )
        if not np.isfinite(X).all():
            raise ValueError("X must not contain NaN or infinite values")
        return X
