"""Diffusion Maps: spectral embedding from a random walk on the data.

Build an RBF affinity ``K_ij = exp(-||x_i - x_j||^2 / epsilon)``, apply the
alpha-normalisation of Coifman & Lafon (which interpolates between plain
graph-Laplacian normalisation at ``alpha=0``, Laplace-Beltrami at
``alpha=1``, and the recommended compromise ``alpha=0.5``), row-normalise
to get a Markov transition matrix ``P``, and embed with its leading
eigenvectors scaled by ``eigenvalue ** t`` for diffusion time ``t``.

Euclidean distance in the embedding approximates the *diffusion distance*:
how differently random walks starting at two points spread over the data,
which is robust to noise and reveals cluster/manifold structure.
"""
import numpy as np


def _validate_X(X):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be a 2-D array, got {X.ndim}-D")
    if X.shape[0] < 3 or X.shape[1] == 0:
        raise ValueError("X must have at least 3 samples and one feature")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X


class DiffusionMaps:
    """Diffusion Maps embedding.

    Parameters
    ----------
    n_components : int, default=2
        Embedding dimensionality; >= 1 and < n_samples.
    alpha : float, default=0.5
        Alpha-normalisation exponent, in [0, 1].
    epsilon : float or None, default=None
        RBF kernel scale in ``exp(-d^2 / epsilon)``.  When ``None``, the
        median squared pairwise distance is used.
    t : int, default=1
        Diffusion time (power applied to eigenvalues); must be >= 0.
    """

    def __init__(self, n_components=2, alpha=0.5, epsilon=None, t=1):
        if not isinstance(n_components, (int, np.integer)) or n_components < 1:
            raise ValueError(f"n_components must be a positive integer, got {n_components!r}")
        if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
        if epsilon is not None and (
            not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon <= 0
        ):
            raise ValueError(f"epsilon must be positive or None, got {epsilon!r}")
        if not isinstance(t, (int, np.integer)) or t < 0:
            raise ValueError(f"t must be a non-negative integer, got {t!r}")
        self.n_components = int(n_components)
        self.alpha = float(alpha)
        self.epsilon = None if epsilon is None else float(epsilon)
        self.t = int(t)

    def fit(self, X):
        """Compute the diffusion embedding of ``X`` (stored in ``embedding_``)."""
        X = _validate_X(X)
        n = X.shape[0]
        if self.n_components >= n:
            raise ValueError(
                f"n_components ({self.n_components}) must be < n_samples ({n})"
            )
        sq = np.sum(X ** 2, axis=1)
        dist2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (X @ X.T), 0.0)
        if self.epsilon is None:
            off_diag = dist2[~np.eye(n, dtype=bool)]
            positive = off_diag[off_diag > 0]
            epsilon = float(np.median(positive)) if positive.size else 1.0
        else:
            epsilon = self.epsilon
        self.epsilon_ = epsilon
        K = np.exp(-dist2 / epsilon)
        # Alpha normalisation: divide out sampling-density effects.
        q = K.sum(axis=1)
        if np.any(q <= 0):
            raise ValueError("affinity has empty rows; increase epsilon")
        K_alpha = K / np.outer(q ** self.alpha, q ** self.alpha)
        d = K_alpha.sum(axis=1)
        # Markov transition matrix (rows sum to 1).
        self.markov_matrix_ = K_alpha / d[:, None]
        # Eigendecompose the symmetric conjugate of P for stability:
        # S = D^-1/2 K_alpha D^-1/2 shares eigenvalues with P, and the
        # right eigenvectors of P are psi = D^-1/2 v.
        d_inv_sqrt = 1.0 / np.sqrt(d)
        S = d_inv_sqrt[:, None] * K_alpha * d_inv_sqrt[None, :]
        S = 0.5 * (S + S.T)
        eigenvalues, eigenvectors = np.linalg.eigh(S)
        order = np.argsort(eigenvalues)[::-1]  # descending; first is trivial ~1
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        self.eigenvalues_ = eigenvalues[1 : self.n_components + 1]
        psi = d_inv_sqrt[:, None] * eigenvectors[:, 1 : self.n_components + 1]
        # Diffusion coordinates: scale each axis by lambda^t.
        self.embedding_ = psi * (self.eigenvalues_ ** self.t)[None, :]
        self.n_samples_ = n
        return self

    def fit_transform(self, X):
        """Fit and return the embedding, shape (n_samples, n_components)."""
        return self.fit(X).embedding_

    def diffusion_distance(self, i, j):
        """Diffusion distance between fitted points ``i`` and ``j``.

        Approximated by Euclidean distance in the diffusion embedding.
        """
        if not hasattr(self, "embedding_"):
            raise ValueError("DiffusionMaps is not fitted yet; call fit first")
        for idx in (i, j):
            if not isinstance(idx, (int, np.integer)) or not 0 <= idx < self.n_samples_:
                raise ValueError(
                    f"index must be an integer in [0, {self.n_samples_}), got {idx!r}"
                )
        return float(np.linalg.norm(self.embedding_[i] - self.embedding_[j]))
