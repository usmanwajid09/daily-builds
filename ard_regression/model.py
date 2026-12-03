"""Automatic Relevance Determination (ARD) regression.

Bayesian linear regression with a separate Gaussian prior precision
(alpha_j) per feature:

    y = X w + eps,   eps ~ N(0, beta^-1),   w_j ~ N(0, alpha_j^-1)

Evidence maximisation (type-II maximum likelihood) via MacKay's
fixed-point updates tunes each alpha_j and the noise precision beta.
Features that explain nothing get alpha_j -> infinity, so their
coefficient collapses to zero: the model prunes irrelevant features
by itself, while relevant features keep finite precisions and
coefficients close to the truth. Pure numpy, no sklearn/scipy.
"""
import numpy as np


class ARDRegressor:
    """ARD regression via evidence maximisation (MacKay updates).

    Parameters
    ----------
    alpha_init : float, default 1.0
        Starting value for every per-feature prior precision.
    beta_init : float, default 1.0
        Starting value for the noise precision (1 / noise variance).
    max_iter : int, default 500
        Maximum evidence-maximisation iterations.
    tol : float, default 1e-6
        Convergence tolerance on the relative change of alpha and beta.
    prune_threshold : float, default 1e6
        A feature whose precision exceeds this is pruned: its
        coefficient is set to exactly 0 and it leaves the active set.
    fit_intercept : bool, default True
        If True, X and y are centred before fitting and the intercept
        is recovered from the means afterwards.
    """

    def __init__(self, alpha_init=1.0, beta_init=1.0, max_iter=500,
                 tol=1e-6, prune_threshold=1e6, fit_intercept=True):
        if not np.isfinite(alpha_init) or alpha_init <= 0:
            raise ValueError("alpha_init must be a positive finite number, "
                             "got %r" % (alpha_init,))
        if not np.isfinite(beta_init) or beta_init <= 0:
            raise ValueError("beta_init must be a positive finite number, "
                             "got %r" % (beta_init,))
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) \
                or max_iter <= 0:
            raise ValueError("max_iter must be a positive integer, got %r"
                             % (max_iter,))
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be a positive finite number, got %r"
                             % (tol,))
        if not np.isfinite(prune_threshold) or prune_threshold <= 0:
            raise ValueError("prune_threshold must be a positive finite "
                             "number, got %r" % (prune_threshold,))
        self.alpha_init = float(alpha_init)
        self.beta_init = float(beta_init)
        self.max_iter = max_iter
        self.tol = float(tol)
        self.prune_threshold = float(prune_threshold)
        self.fit_intercept = bool(fit_intercept)
        self._fitted = False

    # -- fitting -----------------------------------------------------
    def fit(self, X, y):
        """Fit ARD regression by evidence maximisation.

        Parameters
        ----------
        X : (n_samples, n_features) array
        y : (n_samples,) array
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array, got shape %s"
                             % (X.shape,))
        if y.ndim != 1:
            raise ValueError("y must be a 1-D array, got shape %s"
                             % (y.shape,))
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be non-empty, got shape %s"
                             % (X.shape,))
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of samples, "
                             "got %d and %d" % (X.shape[0], y.shape[0]))
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values")

        n, p = X.shape
        self.n_features_in_ = p
        self.X_mean_ = X.mean(axis=0) if self.fit_intercept else np.zeros(p)
        self.y_mean_ = float(y.mean()) if self.fit_intercept else 0.0
        Xc = X - self.X_mean_
        yc = y - self.y_mean_

        alpha = np.full(p, self.alpha_init)
        beta = self.beta_init
        active = np.ones(p, dtype=bool)
        evidence_history = []

        for it in range(self.max_iter):
            Xa = Xc[:, active]
            a_act = alpha[active]
            # Posterior covariance and mean on the active set:
            #   Sigma = (beta X'X + diag(alpha))^-1,  m = beta Sigma X'y
            S_inv = beta * (Xa.T @ Xa) + np.diag(a_act)
            try:
                Sigma = np.linalg.inv(S_inv)
            except np.linalg.LinAlgError:
                Sigma = np.linalg.pinv(S_inv)
            m = beta * (Sigma @ (Xa.T @ yc))

            # Effective number of well-determined parameters per feature.
            gamma = 1.0 - a_act * np.diag(Sigma)
            gamma = np.clip(gamma, 0.0, 1.0)

            # MacKay fixed-point updates.
            m_safe = np.where(np.abs(m) > 1e-12, m, np.nan)
            alpha_new = np.where(np.isnan(m_safe), np.inf,
                                 gamma / m_safe ** 2)
            resid = yc - Xa @ m
            rss = float(resid @ resid)
            denom = n - float(gamma.sum())
            beta_new = denom / rss if rss > 1e-12 and denom > 0 else beta

            # Log marginal likelihood (evidence) of the active model.
            sign, logdet = np.linalg.slogdet(S_inv)
            if sign <= 0:
                logdet = np.log(np.abs(np.linalg.det(S_inv)) + 1e-300)
            evidence = 0.5 * (float(np.log(a_act).sum())
                              + n * np.log(beta_new)
                              - logdet
                              - beta_new * rss
                              - float(m @ (a_act * m))
                              - n * np.log(2.0 * np.pi))
            evidence_history.append(evidence)

            # Convergence: relative change of alpha and beta.
            rel_alpha = np.max(np.abs(alpha_new - a_act)
                               / np.maximum(np.abs(a_act), 1e-12))
            rel_beta = abs(beta_new - beta) / max(abs(beta), 1e-12)
            alpha[active] = alpha_new
            beta = beta_new
            if rel_alpha < self.tol and rel_beta < self.tol:
                break

            # Prune features whose precision has blown up: their
            # coefficient is effectively zero and they leave the model.
            newly_pruned = active.copy()
            newly_pruned[active] = alpha[active] > self.prune_threshold
            if newly_pruned.any():
                alpha[newly_pruned] = np.inf
                active &= ~newly_pruned
                if not active.any():
                    break

        # Final posterior mean on whatever is still active.
        coef = np.zeros(p)
        if active.any():
            Xa = Xc[:, active]
            S_inv = beta * (Xa.T @ Xa) + np.diag(alpha[active])
            try:
                Sigma = np.linalg.inv(S_inv)
            except np.linalg.LinAlgError:
                Sigma = np.linalg.pinv(S_inv)
            coef[active] = beta * (Sigma @ (Xa.T @ yc))

        self.coef_ = coef
        self.alpha_ = alpha
        self.beta_ = float(beta)
        self.intercept_ = float(self.y_mean_
                                - self.X_mean_ @ coef)
        self.active_ = active
        self.log_evidence_history_ = evidence_history
        self.log_evidence_ = float(evidence_history[-1])
        self.n_iter_ = len(evidence_history)
        self._fitted = True
        return self

    # -- helpers -----------------------------------------------------
    def _require_fitted(self):
        if not self._fitted:
            raise ValueError("model is not fitted yet — call fit() first")

    @property
    def relevant_features_(self):
        """Indices of features that survived pruning (finite alpha)."""
        self._require_fitted()
        return np.where(np.isfinite(self.alpha_))[0]

    def predict(self, X):
        """Predict y for an (n_samples, n_features) array."""
        self._require_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array, got shape %s"
                             % (X.shape,))
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has %d features, expected %d"
                             % (X.shape[1], self.n_features_in_))
        if X.shape[0] == 0:
            raise ValueError("X must be non-empty")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        """Coefficient of determination R^2 on (X, y)."""
        y = np.asarray(y, dtype=float)
        if y.ndim != 1:
            raise ValueError("y must be a 1-D array, got shape %s"
                             % (y.shape,))
        y_pred = self.predict(X)
        if len(y) != len(y_pred):
            raise ValueError("X and y must have the same number of samples, "
                             "got %d and %d" % (len(y_pred), len(y)))
        ss_res = float(((y - y_pred) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1.0 - ss_res / ss_tot
