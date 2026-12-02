"""Mixture of Experts regressor, from scratch with numpy only.

A softmax gating network routes each input to K linear experts; training
alternates an EM-style E-step (responsibilities from gating probability
times Gaussian expert likelihood) with M-steps (weighted ridge for each
expert, gradient ascent for the gating network).
"""

import numpy as np


class MixtureOfExpertsRegressor:
    """Mixture of linear experts with a softmax gating network.

    Parameters
    ----------
    n_experts : int, default=2
        Number of linear experts. Must be >= 1.
    n_iter : int, default=100
        Number of EM iterations. Must be >= 1.
    learning_rate : float, default=0.5
        Step size for the gating-network gradient ascent. Must be > 0.
    reg : float, default=1e-6
        Ridge penalty for the experts' weighted least squares. Must be >= 0.
    gating_steps : int, default=10
        Gradient-ascent steps for the gating network per EM iteration.
    tol : float, default=1e-4
        Stop early when the log-likelihood improves by less than this.
    random_state : int, optional
        Seed for the random initialisation.

    Attributes
    ----------
    expert_coef_ : ndarray of shape (n_experts, n_features + 1)
        Linear weights (including intercept) of each expert.
    gating_coef_ : ndarray of shape (n_features + 1, n_experts)
        Weights of the softmax gating network.
    sigma_ : float
        Estimated residual standard deviation of the experts.
    """

    def __init__(self, n_experts=2, n_iter=100, learning_rate=0.5,
                 reg=1e-6, gating_steps=10, tol=1e-4, random_state=None):
        if not isinstance(n_experts, (int, np.integer)) or n_experts < 1:
            raise ValueError(f"n_experts must be a positive int, got {n_experts!r}")
        if n_iter < 1:
            raise ValueError(f"n_iter must be >= 1, got {n_iter!r}")
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate!r}")
        if reg < 0:
            raise ValueError(f"reg must be >= 0, got {reg!r}")
        if gating_steps < 1:
            raise ValueError(f"gating_steps must be >= 1, got {gating_steps!r}")
        if tol <= 0:
            raise ValueError(f"tol must be > 0, got {tol!r}")
        self.n_experts = int(n_experts)
        self.n_iter = int(n_iter)
        self.learning_rate = float(learning_rate)
        self.reg = float(reg)
        self.gating_steps = int(gating_steps)
        self.tol = float(tol)
        self.random_state = random_state

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def _add_bias(self, X):
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X, y):
        """Fit the mixture of experts.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,)

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be a 2D array, got shape {X.shape}")
        if y.ndim != 1:
            raise ValueError(f"y must be 1D, got shape {y.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} samples but y has {y.shape[0]}"
            )
        if X.shape[0] == 0:
            raise ValueError("X and y must not be empty")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain only finite values")

        n, d = X.shape
        k = self.n_experts
        rng = np.random.default_rng(self.random_state)
        xb = self._add_bias(X)
        self.n_features_in_ = d

        # Initialise experts near the global least-squares fit, gating small.
        global_w, *_ = np.linalg.lstsq(xb, y, rcond=None)
        self.expert_coef_ = np.tile(global_w, (k, 1)) + rng.normal(
            scale=0.1, size=(k, d + 1)
        )
        self.gating_coef_ = rng.normal(scale=0.1, size=(d + 1, k))
        resid = y - xb @ global_w
        self.sigma_ = max(float(np.std(resid)), 0.1)

        prev_ll = -np.inf
        n_iter_run = 0
        for it in range(self.n_iter):
            n_iter_run = it + 1
            # --- E-step: responsibilities in log space ---
            gate = self._softmax(xb @ self.gating_coef_)
            preds = xb @ self.expert_coef_.T  # (n, k)
            log_lik = (
                -0.5 * ((y[:, None] - preds) / self.sigma_) ** 2
                - np.log(self.sigma_)
                - 0.5 * np.log(2 * np.pi)
            )
            log_joint = np.log(np.clip(gate, 1e-300, None)) + log_lik
            log_norm = log_joint.max(axis=1, keepdims=True)
            unnorm = np.exp(log_joint - log_norm)
            ll = float(np.sum(log_norm[:, 0] + np.log(unnorm.sum(axis=1))))
            resp = unnorm / unnorm.sum(axis=1, keepdims=True)

            # --- M-step: experts (weighted ridge) ---
            for e in range(k):
                r = resp[:, e]
                a = xb.T @ (xb * r[:, None]) + self.reg * np.eye(d + 1)
                b = xb.T @ (r * y)
                self.expert_coef_[e] = np.linalg.solve(a, b)

            # --- M-step: gating (gradient ascent on sum R log G) ---
            for _ in range(self.gating_steps):
                gate = self._softmax(xb @ self.gating_coef_)
                grad = xb.T @ (resp - gate) / n
                self.gating_coef_ += self.learning_rate * grad

            # --- Update noise level ---
            preds = xb @ self.expert_coef_.T
            self.sigma_ = max(
                float(np.sqrt(np.sum(resp * (y[:, None] - preds) ** 2) / n)),
                1e-3,
            )
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll
        self.n_iter_ = n_iter_run
        return self

    def predict(self, X):
        """Predict regression targets for X."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be a 2D array, got shape {X.shape}")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        xb = self._add_bias(X)
        gate = self._softmax(xb @ self.gating_coef_)
        preds = xb @ self.expert_coef_.T
        return np.sum(gate * preds, axis=1)

    def score(self, X, y):
        """Return the R^2 score on (X, y)."""
        y = np.asarray(y, dtype=float)
        preds = self.predict(X)
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1.0 - ss_res / ss_tot
