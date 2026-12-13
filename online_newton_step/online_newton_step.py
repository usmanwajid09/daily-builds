"""Online Newton Step (ONS) for logistic loss (Hazan et al., 2007).

ONS is a second-order online algorithm: it keeps a matrix
``A_t = epsilon * I + sum_s g_s g_s^T`` of accumulated gradient outer
products and steps in the direction ``A_t^-1 g_t``, which rescales the
update by the curvature seen so far.  For exp-concave losses such as
logistic loss this achieves logarithmic regret, far better than plain
online gradient descent.  The inverse is maintained with the
Sherman-Morrison rank-1 update, so each step costs O(d^2) instead of a
fresh O(d^3) inversion:

    A^-1 <- A^-1 - (A^-1 g g^T A^-1) / (1 + g^T A^-1 g)

After each step the weights are projected back onto the Euclidean ball of
the given ``radius`` (the constraint set in the ONS analysis).  A bias
feature is appended internally and is not projected separately.
"""
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class OnlineNewtonStep:
    """Online logistic regression trained with the Online Newton Step.

    Parameters
    ----------
    gamma : float, default=1.0
        Step-size scale: the update is ``w -= (1/gamma) * A^-1 g``.
        Must be positive; smaller gamma means larger steps.
    epsilon : float, default=1.0
        Initial regularisation, ``A_0 = epsilon * I``; must be positive.
    radius : float, default=10.0
        Weights are projected onto the ball ``||w|| <= radius``; positive.
    """

    def __init__(self, gamma=1.0, epsilon=1.0, radius=10.0):
        for name, value in (("gamma", gamma), ("epsilon", epsilon), ("radius", radius)):
            if not np.isscalar(value) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive number, got {value!r}")
        self.gamma, self.epsilon, self.radius = float(gamma), float(epsilon), float(radius)
        self._w = None
        self.n_updates_ = 0

    def _init_state(self, n_features):
        self.n_features_in_ = n_features
        dim = n_features + 1  # + bias
        self._w = np.zeros(dim)
        self._A_inv = np.eye(dim) / self.epsilon

    @property
    def coef_(self):
        if self._w is None:
            raise ValueError("model has not seen any data yet; call partial_fit first")
        return self._w[:-1].copy()

    @property
    def intercept_(self):
        if self._w is None:
            raise ValueError("model has not seen any data yet; call partial_fit first")
        return float(self._w[-1])

    def partial_fit(self, X, y):
        """One online pass over ``X``/``y`` (labels must be 0/1)."""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty 2-D array (or a single 1-D sample)")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        y = np.asarray(y, dtype=float).ravel()
        if y.shape[0] != X.shape[0]:
            raise ValueError(
                f"X and y have inconsistent lengths: {X.shape[0]} vs {y.shape[0]}"
            )
        if not np.all(np.isin(y, (0.0, 1.0))):
            raise ValueError("y labels must be 0 or 1")
        if self._w is None:
            self._init_state(X.shape[1])
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}"
            )
        for xi, yi in zip(X, y):
            x_aug = np.append(xi, 1.0)
            grad = (_sigmoid(x_aug @ self._w) - yi) * x_aug
            # Sherman-Morrison rank-1 inverse update for A += g g^T.
            A_inv_g = self._A_inv @ grad
            denom = 1.0 + grad @ A_inv_g
            self._A_inv -= np.outer(A_inv_g, A_inv_g) / denom
            self._A_inv = 0.5 * (self._A_inv + self._A_inv.T)
            self._w = self._w - (self._A_inv @ grad) / self.gamma
            norm = np.linalg.norm(self._w)
            if norm > self.radius:
                self._w *= self.radius / norm
            self.n_updates_ += 1
        return self

    def fit(self, X, y, epochs=10):
        """Train for ``epochs`` online passes over the data."""
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
        for _ in range(epochs):
            self.partial_fit(X, y)
        return self

    def predict_proba(self, X):
        """Return P(y=1) for each row of ``X``."""
        if self._w is None:
            raise ValueError("model has not seen any data yet; call partial_fit first")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError(f"X must be a 2-D array, got {X.ndim}-D")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}"
            )
        return _sigmoid(X @ self.coef_ + self.intercept_)

    def predict(self, X):
        """Predict 0/1 labels (threshold 0.5)."""
        return (self.predict_proba(X) >= 0.5).astype(int)

    def score(self, X, y):
        """Return mean accuracy on ``X``, ``y``."""
        y = np.asarray(y).ravel()
        preds = self.predict(X)
        if y.shape[0] != preds.shape[0]:
            raise ValueError(
                f"X and y have inconsistent lengths: {preds.shape[0]} vs {y.shape[0]}"
            )
        return float(np.mean(preds == y))
