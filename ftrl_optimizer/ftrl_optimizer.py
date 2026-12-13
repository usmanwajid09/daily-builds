"""FTRL-Proximal online logistic regression (McMahan et al., 2013).

Follow-The-Regularized-Leader with per-coordinate adaptive learning rates
and an L1 penalty that produces genuinely sparse weights — the workhorse
behind large-scale click-through-rate models.  Each coordinate keeps two
accumulators: ``z`` (gradient history corrected for learning-rate changes)
and ``n`` (sum of squared gradients).  The weight is recovered in closed
form, and is exactly zero while ``|z| <= l1``:

    w_i = 0                                            if |z_i| <= l1
    w_i = -(z_i - sign(z_i) * l1)
          / ((beta + sqrt(n_i)) / alpha + l2)          otherwise

Training is online: call ``partial_fit`` with one sample or a mini-batch,
as many times as data arrives.  A bias term is learned the same way but
without L1 shrinkage.
"""
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


class FTRLLogisticRegression:
    """Online logistic regression trained with FTRL-Proximal.

    Parameters
    ----------
    alpha : float, default=0.1
        Learning-rate scale; must be positive.
    beta : float, default=1.0
        Smoothing constant in the per-coordinate learning rate; >= 0.
    l1 : float, default=0.0
        L1 penalty strength; larger gives sparser weights.  >= 0.
    l2 : float, default=1.0
        L2 penalty strength; >= 0.
    """

    def __init__(self, alpha=0.1, beta=1.0, l1=0.0, l2=1.0):
        for name, value, strict in (
            ("alpha", alpha, True), ("beta", beta, False),
            ("l1", l1, False), ("l2", l2, False),
        ):
            if not np.isscalar(value) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number, got {value!r}")
            if strict and value <= 0:
                raise ValueError(f"{name} must be positive, got {value!r}")
            if not strict and value < 0:
                raise ValueError(f"{name} must be non-negative, got {value!r}")
        self.alpha, self.beta = float(alpha), float(beta)
        self.l1, self.l2 = float(l1), float(l2)
        self._z = None
        self.n_updates_ = 0

    # -- internal state -------------------------------------------------
    def _init_state(self, n_features):
        self.n_features_in_ = n_features
        self._z = np.zeros(n_features)
        self._n = np.zeros(n_features)
        self._z_bias = 0.0
        self._n_bias = 0.0

    def _weights(self):
        z, n = self._z, self._n
        w = np.zeros_like(z)
        active = np.abs(z) > self.l1
        denom = (self.beta + np.sqrt(n)) / self.alpha + self.l2
        w[active] = -(z[active] - np.sign(z[active]) * self.l1) / denom[active]
        bias = -self._z_bias / ((self.beta + np.sqrt(self._n_bias)) / self.alpha + self.l2)
        return w, float(bias)

    @property
    def coef_(self):
        """Current weight vector (zeros where L1 has pruned a feature)."""
        if self._z is None:
            raise ValueError("model has not seen any data yet; call partial_fit first")
        return self._weights()[0]

    @property
    def intercept_(self):
        if self._z is None:
            raise ValueError("model has not seen any data yet; call partial_fit first")
        return self._weights()[1]

    def sparsity(self):
        """Fraction of weights that are exactly zero."""
        return float(np.mean(self.coef_ == 0.0))

    # -- training -------------------------------------------------------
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
        if self._z is None:
            self._init_state(X.shape[1])
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}"
            )
        for xi, yi in zip(X, y):
            w, bias = self._weights()
            grad = (_sigmoid(xi @ w + bias) - yi) * xi
            grad_bias = _sigmoid(xi @ w + bias) - yi
            # FTRL update: sigma tracks the learning-rate change.
            n_new = self._n + grad ** 2
            sigma = (np.sqrt(n_new) - np.sqrt(self._n)) / self.alpha
            self._z += grad - sigma * w
            self._n = n_new
            n_bias_new = self._n_bias + grad_bias ** 2
            sigma_bias = (np.sqrt(n_bias_new) - np.sqrt(self._n_bias)) / self.alpha
            self._z_bias += grad_bias - sigma_bias * bias
            self._n_bias = n_bias_new
            self.n_updates_ += 1
        return self

    def fit(self, X, y, epochs=10):
        """Train for ``epochs`` online passes over the data."""
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError(f"epochs must be a positive integer, got {epochs!r}")
        for _ in range(epochs):
            self.partial_fit(X, y)
        return self

    # -- inference ------------------------------------------------------
    def predict_proba(self, X):
        """Return P(y=1) for each row of ``X``."""
        if self._z is None:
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
        w, bias = self._weights()
        return _sigmoid(X @ w + bias)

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
