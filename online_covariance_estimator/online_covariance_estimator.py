"""Online mean / covariance / correlation via Welford's method (numpy only).

Welford's algorithm maintains a running mean and a matrix ``M2`` of
summed squared/cross deviations, updating both with each new sample in
O(d^2) time and O(d^2) memory — no need to store the data or make a
second pass, and it avoids the catastrophic cancellation of the naive
``E[x^2] - E[x]^2`` formula.  Two estimators fitted on disjoint shards
can be combined exactly with Chan et al.'s parallel update, which is
how the statistics from parallel workers or data partitions merge.
"""

from __future__ import annotations

import numpy as np


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


class OnlineCovarianceEstimator:
    """Streaming mean, covariance and correlation estimator.

    Parameters
    ----------
    n_features : int, optional
        Feature dimension.  If omitted it is inferred from the first
        sample and enforced for every later sample.
    """

    def __init__(self, n_features=None):
        self.n_features = (
            None if n_features is None
            else _validate_positive_int(n_features, "n_features")
        )
        self._count = 0
        self._mean = (
            None if self.n_features is None else np.zeros(self.n_features)
        )
        self._m2 = (
            None if self.n_features is None
            else np.zeros((self.n_features, self.n_features))
        )

    # -- ingestion ---------------------------------------------------
    def _prepare(self, x):
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 1:
            raise ValueError(
                f"a sample must be a 1-D vector, got shape {arr.shape}; "
                f"use update_batch for 2-D data"
            )
        if arr.shape[0] == 0:
            raise ValueError("a sample must have at least one feature")
        if not np.all(np.isfinite(arr)):
            raise ValueError("samples must contain only finite values")
        if self.n_features is None:
            self.n_features = arr.shape[0]
            self._mean = np.zeros(self.n_features)
            self._m2 = np.zeros((self.n_features, self.n_features))
        elif arr.shape[0] != self.n_features:
            raise ValueError(
                f"sample has {arr.shape[0]} features, "
                f"expected {self.n_features}"
            )
        return arr

    def update(self, x):
        """Incorporate one sample vector ``x`` (Welford update)."""
        x = self._prepare(x)
        self._count += 1
        delta = x - self._mean
        self._mean += delta / self._count
        # Second deviation uses the *updated* mean; this is the step
        # that keeps the algorithm numerically stable.
        delta2 = x - self._mean
        self._m2 += np.outer(delta, delta2)
        return self

    def update_batch(self, X):
        """Incorporate every row of a 2-D array ``X``."""
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(
                f"X must be a 2-D array of samples, got shape {arr.shape}"
            )
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("X must have at least one row and one column")
        if not np.all(np.isfinite(arr)):
            raise ValueError("X must contain only finite values")
        for row in arr:
            self.update(row)
        return self

    # sklearn-style alias
    partial_fit = update_batch

    @classmethod
    def from_batch(cls, X):
        """Build an estimator already fitted on the rows of ``X``."""
        return cls().update_batch(X)

    # -- merging -----------------------------------------------------
    def merge(self, other):
        """Return a new estimator for the union of both data streams.

        Uses Chan et al.'s parallel update; neither input is modified.
        Merging with an empty estimator returns a copy of the other.
        """
        if not isinstance(other, OnlineCovarianceEstimator):
            raise ValueError(
                f"can only merge with another OnlineCovarianceEstimator, "
                f"got {type(other).__name__}"
            )
        if (
            self.n_features is not None
            and other.n_features is not None
            and self.n_features != other.n_features
        ):
            raise ValueError(
                f"feature counts differ: {self.n_features} vs {other.n_features}"
            )
        if self._count == 0 or other._count == 0:
            source = other if self._count == 0 else self
            clone = OnlineCovarianceEstimator(n_features=source.n_features)
            clone._count = source._count
            if source._mean is not None:
                clone._mean = source._mean.copy()
                clone._m2 = source._m2.copy()
            return clone
        merged = OnlineCovarianceEstimator(n_features=self.n_features)
        n = self._count + other._count
        delta = other._mean - self._mean
        merged._count = n
        merged._mean = self._mean + delta * (other._count / n)
        merged._m2 = (
            self._m2 + other._m2
            + np.outer(delta, delta) * (self._count * other._count / n)
        )
        return merged

    # -- results -----------------------------------------------------
    @property
    def count_(self):
        """Number of samples seen so far."""
        return self._count

    n_samples_seen_ = count_

    def _require_data(self, what):
        if self._count == 0:
            raise ValueError(
                f"no samples seen yet; cannot report {what} before update()"
            )

    @property
    def mean_(self):
        """Running mean vector (a copy)."""
        self._require_data("the mean")
        return self._mean.copy()

    def covariance(self, ddof=1):
        """Covariance matrix with ``ddof`` delta degrees of freedom.

        ``ddof=1`` (default) is the unbiased sample covariance;
        ``ddof=0`` is the population covariance.  With too few samples
        for the requested ``ddof`` a zero matrix is returned.
        """
        self._require_data("the covariance")
        if isinstance(ddof, bool) or not isinstance(ddof, (int, np.integer)):
            raise ValueError(f"ddof must be a non-negative integer, got {ddof!r}")
        if ddof < 0:
            raise ValueError(f"ddof must be a non-negative integer, got {ddof}")
        denom = self._count - int(ddof)
        if denom <= 0:
            return np.zeros_like(self._m2)
        return self._m2 / denom

    @property
    def covariance_(self):
        """Unbiased sample covariance matrix (ddof=1)."""
        return self.covariance(ddof=1)

    @property
    def population_covariance_(self):
        """Population covariance matrix (ddof=0)."""
        return self.covariance(ddof=0)

    @property
    def variance_(self):
        """Per-feature sample variance (diagonal of ``covariance_``)."""
        return np.diag(self.covariance_).copy()

    @property
    def std_(self):
        """Per-feature sample standard deviation."""
        return np.sqrt(self.variance_)

    @property
    def correlation_(self):
        """Correlation matrix derived from the sample covariance.

        Features with zero variance get 0 correlation with everything
        (including themselves), rather than NaN.
        """
        cov = self.covariance_
        scale = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(scale > 0, cov / np.where(scale > 0, scale, 1.0), 0.0)
        # Guard against tiny floating-point excursions outside [-1, 1].
        return np.clip(corr, -1.0, 1.0)
