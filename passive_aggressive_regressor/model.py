"""Passive-Aggressive regressor (PA-I / PA-II), from scratch with numpy only.

Online learning: after each sample the weights stay put when the
prediction is within epsilon of the target (passive) and otherwise move
just enough to fix that sample (aggressive). PA-I caps the step at C;
PA-II shrinks it smoothly with C.
"""

import numpy as np


class PassiveAggressiveRegressor:
    """Passive-Aggressive regressor with epsilon-insensitive loss.

    Parameters
    ----------
    C : float, default=1.0
        Aggressiveness / regularisation parameter. Must be > 0.
    epsilon : float, default=0.1
        Insensitivity: errors smaller than this cause no update. Must be >= 0.
    loss : {"epsilon_insensitive", "squared_epsilon_insensitive"}, default="epsilon_insensitive"
        PA-I (capped step) or PA-II (smoothly shrunk step).
    fit_intercept : bool, default=True
        Whether to learn an intercept.
    max_iter : int, default=1000
        Maximum passes over the training data. Must be >= 1.
    shuffle : bool, default=True
        Shuffle the samples before each pass.
    random_state : int, optional
        Seed for the shuffling.
    tol : float, default=1e-3
        Stop early when a full pass makes no update and the mean
        epsilon-insensitive loss is below this.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Learned weights.
    intercept_ : float
        Learned intercept (0.0 when fit_intercept=False).
    n_iter_ : int
        Number of passes actually run.
    """

    def __init__(self, C=1.0, epsilon=0.1, loss="epsilon_insensitive",
                 fit_intercept=True, max_iter=1000, shuffle=True,
                 random_state=None, tol=1e-3):
        if C <= 0:
            raise ValueError(f"C must be > 0, got {C!r}")
        if epsilon < 0:
            raise ValueError(f"epsilon must be >= 0, got {epsilon!r}")
        if loss not in ("epsilon_insensitive", "squared_epsilon_insensitive"):
            raise ValueError(
                "loss must be 'epsilon_insensitive' or "
                f"'squared_epsilon_insensitive', got {loss!r}"
            )
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter!r}")
        if tol < 0:
            raise ValueError(f"tol must be >= 0, got {tol!r}")
        self.C = float(C)
        self.epsilon = float(epsilon)
        self.loss = loss
        self.fit_intercept = bool(fit_intercept)
        self.max_iter = int(max_iter)
        self.shuffle = bool(shuffle)
        self.random_state = random_state
        self.tol = float(tol)

    def _init(self, n_features):
        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0
        self.n_features_in_ = n_features
        self.n_iter_ = 0

    def _update(self, x, y):
        """One PA update on a single sample. Returns the loss incurred."""
        pred = float(x @ self.coef_) + self.intercept_
        err = y - pred
        loss = max(0.0, abs(err) - self.epsilon)
        if loss == 0.0:
            return 0.0
        norm_sq = float(x @ x)
        # The intercept is updated with the same step, so it counts as an
        # extra unit feature in the squared norm (augmented-vector form).
        if self.fit_intercept:
            norm_sq += 1.0
        if self.loss == "epsilon_insensitive":  # PA-I
            tau = min(self.C, loss / norm_sq) if norm_sq > 0 else self.C
        else:  # PA-II
            tau = loss / (norm_sq + 1.0 / (2.0 * self.C))
        step = tau * np.sign(err)
        self.coef_ += step * x
        if self.fit_intercept:
            self.intercept_ += step
        return loss

    def partial_fit(self, X, y):
        """Update the model with one pass over (X, y).

        Initialises the weights on the first call. Returns self.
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
        if not hasattr(self, "coef_"):
            self._init(X.shape[1])
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}"
            )
        for xi, yi in zip(X, y):
            self._update(xi, float(yi))
        return self

    def fit(self, X, y):
        """Fit by repeated online passes over the training data.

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

        self._init(X.shape[1])
        rng = np.random.default_rng(self.random_state)
        n = X.shape[0]
        for epoch in range(self.max_iter):
            idx = rng.permutation(n) if self.shuffle else np.arange(n)
            total_loss = 0.0
            for i in idx:
                total_loss += self._update(X[i], float(y[i]))
            self.n_iter_ = epoch + 1
            if total_loss / n < self.tol:
                break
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
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        """Return the R^2 score on (X, y)."""
        y = np.asarray(y, dtype=float)
        preds = self.predict(X)
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1.0 - ss_res / ss_tot
