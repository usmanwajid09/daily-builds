"""Regressor chain for multioutput regression (Read et al., 2011).

Targets are predicted one at a time in a fixed order; each ridge model
sees the original features plus the *true* values of the targets earlier
in the chain during fitting, and the *predicted* values of those targets
at prediction time.  This lets the model exploit correlations between
outputs that independent per-target regressors ignore.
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


def _validate_Y(Y, n):
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    if Y.ndim != 2 or Y.shape[0] != n or Y.shape[1] == 0:
        raise ValueError("Y must be 2D with one row per sample and >= 1 target")
    if not np.all(np.isfinite(Y)):
        raise ValueError("Y must contain only finite values")
    return Y


class RegressorChain:
    """Chain of ridge regressors over multiple targets.

    Parameters
    ----------
    alpha : float
        Ridge penalty for every base learner (intercept unpenalised).
    order : sequence of int or None
        Permutation of ``range(n_targets)`` giving the chain order;
        ``None`` uses the natural order 0, 1, 2, ...

    Attributes
    ----------
    order_ : the chain order used.
    coefs_ : list of coefficient arrays, one per target in chain order;
        the k-th has ``n_features + k`` entries (features, then earlier
        targets in chain order).
    intercepts_ : list of intercepts aligned with ``coefs_``.
    """

    def __init__(self, alpha=1.0, order=None):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = float(alpha)
        self.order = order

    def _resolve_order(self, n_targets):
        if self.order is None:
            return list(range(n_targets))
        order = list(self.order)
        if (len(order) != n_targets
                or sorted(order) != list(range(n_targets))
                or any(not isinstance(o, (int, np.integer)) or isinstance(o, bool)
                       for o in order)):
            raise ValueError(
                f"order must be a permutation of range({n_targets}), got {order}")
        return [int(o) for o in order]

    def fit(self, X, Y):
        X = _validate_X(X)
        Y = _validate_Y(Y, len(X))
        n, p = X.shape
        self.n_features_in_ = p
        self.n_targets_ = Y.shape[1]
        self.order_ = self._resolve_order(self.n_targets_)
        self.coefs_ = []
        self.intercepts_ = []
        for k, target in enumerate(self.order_):
            earlier = self.order_[:k]
            features = np.column_stack([X, Y[:, earlier]]) if earlier else X
            design = np.column_stack([np.ones(n), features])
            penalty = np.eye(design.shape[1]) * self.alpha
            penalty[0, 0] = 0.0
            lhs = design.T @ design + penalty
            rhs = design.T @ Y[:, target]
            try:
                beta = np.linalg.solve(lhs, rhs)
            except np.linalg.LinAlgError:
                beta = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
            self.intercepts_.append(float(beta[0]))
            self.coefs_.append(beta[1:].copy())
        return self

    def predict(self, X):
        """Predict all targets; returns an (n, n_targets) array."""
        if not hasattr(self, "coefs_"):
            raise ValueError("RegressorChain is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        out = np.zeros((len(X), self.n_targets_))
        for k, target in enumerate(self.order_):
            earlier = self.order_[:k]
            features = np.column_stack([X, out[:, earlier]]) if earlier else X
            out[:, target] = features @ self.coefs_[k] + self.intercepts_[k]
        return out

    def score(self, X, Y):
        """Mean R^2 across targets (higher is better, 1 is perfect)."""
        Y = _validate_Y(Y, len(_validate_X(X)))
        if Y.shape[1] != getattr(self, "n_targets_", Y.shape[1]):
            raise ValueError(
                f"Y has {Y.shape[1]} targets, expected {self.n_targets_}")
        pred = self.predict(X)
        scores = []
        for j in range(Y.shape[1]):
            ss_res = float(np.sum((Y[:, j] - pred[:, j]) ** 2))
            ss_tot = float(np.sum((Y[:, j] - Y[:, j].mean()) ** 2))
            scores.append(1.0 - ss_res / ss_tot if ss_tot > 0
                          else (1.0 if ss_res == 0 else 0.0))
        return float(np.mean(scores))
