"""t-digest style streaming quantile estimator.

Keeps a bounded set of weighted centroids that summarise a numeric
stream, giving accurate quantile / CDF estimates (especially in the
tails) without storing every observation.  Digests can be merged, so
partial results from shards or time windows combine cleanly.
"""

import math


class TDigest:
    """Streaming quantile estimator based on merging centroids.

    Parameters
    ----------
    compression : int
        Controls accuracy vs. memory.  Higher values keep more
        centroids.  Must be at least 10.
    """

    def __init__(self, compression=100):
        if isinstance(compression, bool) or not isinstance(compression, int):
            raise ValueError("compression must be an integer")
        if compression < 10:
            raise ValueError("compression must be at least 10")
        self.compression = compression
        self._centroids = []  # list of [mean, weight], kept sorted after compress
        self._count = 0.0
        self._min = None
        self._max = None

    # ------------------------------------------------------------------ add
    def add(self, x, weight=1.0):
        """Add one observation ``x`` with a positive ``weight``."""
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("x must be a real number")
        if not math.isfinite(x):
            raise ValueError("x must be finite (not NaN or infinity)")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError("weight must be a real number")
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("weight must be positive and finite")
        x = float(x)
        weight = float(weight)
        self._centroids.append([x, weight])
        self._count += weight
        self._min = x if self._min is None else min(self._min, x)
        self._max = x if self._max is None else max(self._max, x)
        if len(self._centroids) > 10 * self.compression:
            self._compress()
        return self

    def add_many(self, values):
        """Add every value from an iterable."""
        try:
            iterator = iter(values)
        except TypeError:
            raise ValueError("values must be an iterable of numbers") from None
        for value in iterator:
            self.add(value)
        return self

    def merge(self, other):
        """Merge another :class:`TDigest` into this one (in place)."""
        if not isinstance(other, TDigest):
            raise ValueError("can only merge another TDigest")
        if other._count == 0:
            return self
        self._centroids.extend([list(c) for c in other._centroids])
        self._count += other._count
        self._min = other._min if self._min is None else min(self._min, other._min)
        self._max = other._max if self._max is None else max(self._max, other._max)
        self._compress()
        return self

    # ------------------------------------------------------------- compress
    def _compress(self):
        """Merge nearby centroids, keeping tail centroids small.

        A centroid centred at quantile ``q`` may hold at most
        ``4 * N / compression * q * (1 - q)`` weight, so resolution is
        finest near q=0 and q=1 where tail accuracy matters most.
        """
        if len(self._centroids) <= 1:
            return
        centroids = sorted(self._centroids, key=lambda c: c[0])
        total = self._count
        merged = []
        cumulative = 0.0
        current_mean, current_weight = centroids[0]
        for mean, weight in centroids[1:]:
            proposed = current_weight + weight
            q = (cumulative + proposed / 2.0) / total
            limit = max(1.0, 4.0 * total / self.compression * q * (1.0 - q))
            if proposed <= limit:
                current_mean = (
                    current_mean * current_weight + mean * weight
                ) / proposed
                current_weight = proposed
            else:
                merged.append([current_mean, current_weight])
                cumulative += current_weight
                current_mean, current_weight = mean, weight
        merged.append([current_mean, current_weight])
        self._centroids = merged

    def _sorted_centroids(self):
        self._compress()
        return self._centroids

    # ---------------------------------------------------------------- query
    @property
    def count(self):
        """Total weight (number of observations, if unweighted)."""
        return self._count

    @property
    def min(self):
        if self._min is None:
            raise ValueError("digest is empty: no observations added")
        return self._min

    @property
    def max(self):
        if self._max is None:
            raise ValueError("digest is empty: no observations added")
        return self._max

    def __len__(self):
        """Number of centroids currently stored."""
        return len(self._centroids)

    def centroids(self):
        """Return a copy of the ``(mean, weight)`` centroids, sorted."""
        return [(mean, weight) for mean, weight in self._sorted_centroids()]

    def quantile(self, q):
        """Estimate the value below which fraction ``q`` of data falls."""
        if isinstance(q, bool) or not isinstance(q, (int, float)):
            raise ValueError("q must be a real number between 0 and 1")
        if not math.isfinite(q) or q < 0 or q > 1:
            raise ValueError("q must be between 0 and 1 inclusive")
        if self._count == 0:
            raise ValueError("digest is empty: no observations added")
        if q == 0:
            return self._min
        if q == 1:
            return self._max
        centroids = self._sorted_centroids()
        if len(centroids) == 1:
            return centroids[0][0]
        # Anchor points: (cumulative fraction at centroid centre, mean),
        # bracketed by the exact min / max.
        points = [(0.0, self._min)]
        cumulative = 0.0
        for mean, weight in centroids:
            centre = (cumulative + weight / 2.0) / self._count
            points.append((centre, mean))
            cumulative += weight
        points.append((1.0, self._max))
        for (q0, v0), (q1, v1) in zip(points, points[1:]):
            if q0 <= q <= q1:
                if q1 == q0:
                    return v1
                fraction = (q - q0) / (q1 - q0)
                return v0 + fraction * (v1 - v0)
        return self._max

    def cdf(self, x):
        """Estimate the fraction of observations <= ``x``."""
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("x must be a real number")
        if not math.isfinite(x):
            raise ValueError("x must be finite (not NaN or infinity)")
        if self._count == 0:
            raise ValueError("digest is empty: no observations added")
        if x < self._min:
            return 0.0
        if x >= self._max:
            return 1.0
        centroids = self._sorted_centroids()
        points = [(self._min, 0.0)]
        cumulative = 0.0
        for mean, weight in centroids:
            centre = (cumulative + weight / 2.0) / self._count
            points.append((mean, centre))
            cumulative += weight
        points.append((self._max, 1.0))
        for (v0, q0), (v1, q1) in zip(points, points[1:]):
            if v0 <= x <= v1:
                if v1 == v0:
                    return q1
                fraction = (x - v0) / (v1 - v0)
                return q0 + fraction * (q1 - q0)
        return 1.0

    def median(self):
        """Estimate the median (the 0.5 quantile)."""
        return self.quantile(0.5)
