"""Canonical Correlation Analysis (CCA) from scratch, numpy only.

Finds linear combinations of two views of the same samples whose
correlation is maximised, via whitening + SVD of the cross-covariance.
"""

import numpy as np


class CanonicalCorrelationAnalysis:
    """Canonical Correlation Analysis for two views of the same data.

    Parameters
    ----------
    n_components : int, default=1
        Number of canonical components to keep. Must be between 1 and
        ``min(n_features_X, n_features_Y)``.
    reg : float, default=1e-8
        Small ridge added to each view's covariance matrix so the
        whitening step stays well conditioned. Must be >= 0.

    Attributes
    ----------
    canonical_correlations_ : ndarray of shape (n_components,)
        Correlation of each pair of canonical variates on the training data.
    x_weights_ : ndarray of shape (n_features_X, n_components)
        Canonical weight vectors for view X.
    y_weights_ : ndarray of shape (n_features_Y, n_components)
        Canonical weight vectors for view Y.
    """

    def __init__(self, n_components=1, reg=1e-8):
        if not isinstance(n_components, (int, np.integer)) or n_components < 1:
            raise ValueError(
                f"n_components must be a positive int, got {n_components!r}"
            )
        if reg < 0:
            raise ValueError(f"reg must be >= 0, got {reg!r}")
        self.n_components = int(n_components)
        self.reg = float(reg)

    @staticmethod
    def _validate_view(A, name):
        A = np.asarray(A, dtype=float)
        if A.ndim != 2:
            raise ValueError(f"{name} must be a 2D array, got shape {A.shape}")
        if A.shape[0] < 2:
            raise ValueError(f"{name} needs at least 2 samples, got {A.shape[0]}")
        if not np.all(np.isfinite(A)):
            raise ValueError(f"{name} must contain only finite values")
        return A

    @staticmethod
    def _whitening(cov, reg):
        """Symmetric whitening matrix W with W @ cov @ W.T == I (approx)."""
        cov = cov + reg * np.eye(cov.shape[0])
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.clip(eigvals, 1e-12, None)
        return eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T

    def fit(self, X, Y):
        """Fit CCA to two views X and Y of the same samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features_X)
        Y : array-like of shape (n_samples, n_features_Y)

        Returns
        -------
        self
        """
        X = self._validate_view(X, "X")
        Y = self._validate_view(Y, "Y")
        if X.shape[0] != Y.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} samples but Y has {Y.shape[0]}"
            )
        max_components = min(X.shape[1], Y.shape[1])
        if self.n_components > max_components:
            raise ValueError(
                f"n_components={self.n_components} exceeds "
                f"min(n_features_X, n_features_Y)={max_components}"
            )
        n = X.shape[0]
        self.x_mean_ = X.mean(axis=0)
        self.y_mean_ = Y.mean(axis=0)
        Xc = X - self.x_mean_
        Yc = Y - self.y_mean_

        cxx = Xc.T @ Xc / (n - 1)
        cyy = Yc.T @ Yc / (n - 1)
        cxy = Xc.T @ Yc / (n - 1)

        wx = self._whitening(cxx, self.reg)
        wy = self._whitening(cyy, self.reg)
        m = wx @ cxy @ wy
        u, s, vt = np.linalg.svd(m, full_matrices=False)

        k = self.n_components
        self.x_weights_ = wx @ u[:, :k]
        self.y_weights_ = wy @ vt.T[:, :k]
        self.canonical_correlations_ = np.clip(s[:k], -1.0, 1.0)
        self.n_features_in_ = (X.shape[1], Y.shape[1])
        return self

    def transform(self, X, Y):
        """Project X and Y onto their canonical variates.

        Returns
        -------
        (X_c, Y_c) : tuple of ndarrays, each (n_samples, n_components)
        """
        X = self._validate_view(X, "X")
        Y = self._validate_view(Y, "Y")
        if X.shape[1] != self.n_features_in_[0]:
            raise ValueError(
                f"Expected {self.n_features_in_[0]} features in X, "
                f"got {X.shape[1]}"
            )
        if Y.shape[1] != self.n_features_in_[1]:
            raise ValueError(
                f"Expected {self.n_features_in_[1]} features in Y, "
                f"got {Y.shape[1]}"
            )
        return (
            (X - self.x_mean_) @ self.x_weights_,
            (Y - self.y_mean_) @ self.y_weights_,
        )

    def fit_transform(self, X, Y):
        """Fit CCA and return the canonical variates of X and Y."""
        return self.fit(X, Y).transform(X, Y)

    def score(self, X, Y):
        """Mean correlation between paired canonical variates on (X, Y)."""
        xc, yc = self.transform(X, Y)
        corrs = []
        for j in range(xc.shape[1]):
            if np.std(xc[:, j]) == 0 or np.std(yc[:, j]) == 0:
                corrs.append(0.0)
            else:
                corrs.append(float(np.corrcoef(xc[:, j], yc[:, j])[0, 1]))
        return float(np.mean(corrs))
