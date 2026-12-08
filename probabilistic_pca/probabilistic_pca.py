"""Probabilistic PCA (Tipping & Bishop, 1999) fitted by EM.

Generative model: z ~ N(0, I_q),  x = W z + mu + eps, eps ~ N(0, sigma^2 I).
Unlike plain PCA this gives a proper density p(x) = N(mu, W W^T + sigma^2 I),
posterior latent means via transform(), and a noise-variance estimate.
EM is initialised from the SVD (ordinary PCA) solution.
"""
import numpy as np


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(f"X must be a non-empty 2D array, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


class ProbabilisticPCA:
    def __init__(self, n_components=2, max_iter=200, tol=1e-6):
        if int(n_components) < 1:
            raise ValueError("n_components must be >= 1")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be >= 1")
        if tol <= 0:
            raise ValueError("tol must be positive")
        self.n_components, self.max_iter, self.tol = int(n_components), int(max_iter), float(tol)

    def fit(self, X):
        X = _validate_X(X)
        n, d = X.shape
        q = self.n_components
        if q >= d:
            raise ValueError(f"n_components ({q}) must be < n_features ({d})")
        if n <= q:
            raise ValueError("need more samples than n_components")
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # SVD initialisation: W = U_q (Lambda_q - sigma^2 I)^{1/2}
        _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
        eigvals = s ** 2 / n
        sigma2 = max(float(np.mean(eigvals[q:])) if d > q else 1e-6, 1e-10)
        W = Vt[:q].T * np.sqrt(np.maximum(eigvals[:q] - sigma2, 1e-10))
        prev_ll = -np.inf
        self.log_likelihood_history_ = []
        for it in range(self.max_iter):
            M = W.T @ W + sigma2 * np.eye(q)
            M_inv = np.linalg.inv(M)
            Ez = Xc @ W @ M_inv.T                       # (n, q) posterior means
            Ezz_sum = n * sigma2 * M_inv + Ez.T @ Ez    # sum of E[z z^T]
            W_new = (Xc.T @ Ez) @ np.linalg.inv(Ezz_sum)
            # sigma^2 update (Tipping & Bishop eq. 12)
            resid = np.sum(Xc ** 2) - 2 * np.sum(Ez * (Xc @ W_new)) \
                + np.trace(Ezz_sum @ (W_new.T @ W_new))
            sigma2_new = max(float(resid / (n * d)), 1e-12)
            W, sigma2 = W_new, sigma2_new
            ll = self._mean_log_likelihood(Xc, W, sigma2)
            self.log_likelihood_history_.append(ll)
            self.n_iter_ = it + 1
            if abs(ll - prev_ll) < self.tol:
                break
            prev_ll = ll
        self.components_ = W.T            # (q, d), rows span the latent subspace
        self.W_ = W
        self.noise_variance_ = float(sigma2)
        self.n_features_in_ = d
        return self

    @staticmethod
    def _mean_log_likelihood(Xc, W, sigma2):
        d = Xc.shape[1]
        C = W @ W.T + sigma2 * np.eye(d)
        sign, logdet = np.linalg.slogdet(C)
        if sign <= 0:
            return -np.inf
        solved = np.linalg.solve(C, Xc.T).T
        return float(np.mean(-0.5 * (d * np.log(2 * np.pi) + logdet
                                     + np.sum(Xc * solved, axis=1))))

    def _check_fitted(self, X):
        if not hasattr(self, "W_"):
            raise ValueError("ProbabilisticPCA is not fitted yet; call fit(X) first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X

    def transform(self, X):
        """Posterior mean E[z | x] for each row."""
        X = self._check_fitted(X)
        M = self.W_.T @ self.W_ + self.noise_variance_ * np.eye(self.n_components)
        return (X - self.mean_) @ self.W_ @ np.linalg.inv(M).T

    def inverse_transform(self, Z):
        if not hasattr(self, "W_"):
            raise ValueError("ProbabilisticPCA is not fitted yet; call fit(X) first")
        Z = np.asarray(Z, dtype=float)
        if Z.ndim != 2 or Z.shape[1] != self.n_components:
            raise ValueError(f"Z must have shape (n, {self.n_components}), got {Z.shape}")
        return Z @ self.W_.T + self.mean_

    def reconstruct(self, X):
        return self.inverse_transform(self.transform(X))

    def score_samples(self, X):
        """Per-sample log p(x) under N(mean, W W^T + sigma^2 I)."""
        X = self._check_fitted(X)
        Xc = X - self.mean_
        d = self.n_features_in_
        C = self.W_ @ self.W_.T + self.noise_variance_ * np.eye(d)
        sign, logdet = np.linalg.slogdet(C)
        solved = np.linalg.solve(C, Xc.T).T
        return -0.5 * (d * np.log(2 * np.pi) + logdet + np.sum(Xc * solved, axis=1))

    def log_likelihood(self, X):
        """Mean log-likelihood of X."""
        return float(np.mean(self.score_samples(X)))

    def score(self, X):
        return self.log_likelihood(X)
