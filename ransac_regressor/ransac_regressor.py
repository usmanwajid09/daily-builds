"""RANSAC robust linear regression.

Random Sample Consensus fits ordinary least squares on many small
random subsets of the data, keeps the model whose residuals put the
most points within ``threshold`` (the inliers), then refits OLS on all
inliers of the best model.  Because a clean subset is likely even when
a large fraction of the data is grossly corrupted, RANSAC shrugs off
outliers that would wreck a plain least-squares fit.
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


def _validate_y(y, n):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or len(y) != n:
        raise ValueError("y must be 1D with one value per row of X")
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite values")
    return y


def _ols(X, y):
    design = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta[0], beta[1:]


class RANSACRegressor:
    """RANSAC linear regressor with an absolute residual threshold.

    Parameters
    ----------
    threshold : float
        A point is an inlier when ``|y - prediction| <= threshold``.
        Choose it on the scale of the inlier noise (e.g. ~3 sigma).
    max_trials : int
        Number of random subsets to try.
    min_samples : int or None
        Subset size; defaults to ``n_features + 1`` (the smallest size
        that determines a line/hyperplane).
    random_state : int or None
        Seed for reproducible subset sampling.

    Attributes
    ----------
    coef_, intercept_ : model refit on the best inlier set.
    inlier_mask_ : boolean mask of inliers of the final model.
    n_inliers_ : number of inliers.  n_trials_ : subsets evaluated.
    """

    def __init__(self, threshold=1.0, max_trials=200, min_samples=None,
                 random_state=None):
        if threshold <= 0:
            raise ValueError("threshold must be > 0")
        if int(max_trials) < 1:
            raise ValueError("max_trials must be >= 1")
        if min_samples is not None and int(min_samples) < 1:
            raise ValueError("min_samples must be >= 1")
        self.threshold = float(threshold)
        self.max_trials = int(max_trials)
        self.min_samples = None if min_samples is None else int(min_samples)
        self.random_state = random_state

    def fit(self, X, y):
        X = _validate_X(X)
        y = _validate_y(y, len(X))
        n, p = X.shape
        self.n_features_in_ = p
        min_samples = self.min_samples or (p + 1)
        if min_samples < p + 1:
            raise ValueError(
                f"min_samples must be at least n_features + 1 = {p + 1} "
                "to determine the model")
        if n <= min_samples:
            raise ValueError(
                "need more samples than min_samples to run RANSAC")
        rng = np.random.default_rng(self.random_state)
        best_mask, best_key = None, None
        for _ in range(self.max_trials):
            idx = rng.choice(n, size=min_samples, replace=False)
            intercept, coef = _ols(X[idx], y[idx])
            resid = np.abs(y - (X @ coef + intercept))
            mask = resid <= self.threshold
            # Most inliers wins; ties broken by inlier residual size.
            key = (int(mask.sum()),
                   -float(np.mean(resid[mask] ** 2)) if mask.any() else -np.inf)
            if best_key is None or key > best_key:
                best_key, best_mask = key, mask
                if mask.all():
                    break
        self.n_trials_ = self.max_trials
        if best_mask.sum() < p + 1:
            raise ValueError(
                "no subset found enough inliers; increase threshold "
                "or max_trials")
        self.intercept_, self.coef_ = _ols(X[best_mask], y[best_mask])
        # Recompute the mask against the refit model so it is consistent.
        resid = np.abs(y - (X @ self.coef_ + self.intercept_))
        self.inlier_mask_ = resid <= self.threshold
        self.n_inliers_ = int(self.inlier_mask_.sum())
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("RANSACRegressor is not fitted yet; call fit first")
        X = _validate_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, expected {self.n_features_in_}")
        return X @ self.coef_ + self.intercept_

    def score(self, X, y):
        """R^2 of the robust model (on whatever data is passed in)."""
        y = _validate_y(y, len(np.asarray(X)))
        pred = self.predict(X)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        if ss_tot == 0:
            raise ValueError("R^2 is undefined when y is constant")
        return 1.0 - ss_res / ss_tot
