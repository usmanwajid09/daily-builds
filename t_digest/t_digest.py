"""t-Digest: accurate streaming quantiles, especially in the tails.

Values are summarised as a small set of weighted centroids. A scale
function ``k(q) = compression / (2*pi) * asin(2q - 1)`` caps how much
weight a centroid near quantile ``q`` may hold: centroids near q=0
and q=1 stay tiny (so p99/p999 are sharp) while mid-distribution
centroids may be large. The number of centroids stays O(compression)
no matter how long the stream runs, and digests merge cleanly, which
makes this handy for latency percentiles across many hosts.
"""

import math


def _check_number(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


class TDigest:
    """Streaming quantile estimator with mergeable centroids."""

    def __init__(self, compression=100):
        if (isinstance(compression, bool)
                or not isinstance(compression, (int, float))
                or not math.isfinite(compression) or compression < 10):
            raise ValueError(
                f"compression must be a number >= 10, got {compression!r}")
        self.compression = float(compression)
        self._centroids = []  # sorted list of [mean, weight]
        self._buffer = []     # pending [value, weight]
        self._total_weight = 0.0
        self._sum = 0.0
        self._min = math.inf
        self._max = -math.inf

    @property
    def total_weight(self):
        return self._total_weight

    @property
    def count(self):
        """Total weight added (equals item count for unit weights)."""
        return self._total_weight

    @property
    def min(self):
        if self._total_weight == 0:
            raise ValueError("min of an empty t-digest")
        return self._min

    @property
    def max(self):
        if self._total_weight == 0:
            raise ValueError("max of an empty t-digest")
        return self._max

    @property
    def mean(self):
        if self._total_weight == 0:
            raise ValueError("mean of an empty t-digest")
        return self._sum / self._total_weight

    @property
    def centroids(self):
        """List of (mean, weight) centroids, sorted by mean."""
        self._compress()
        return [(mean, weight) for mean, weight in self._centroids]

    def _scale(self, q):
        q = min(max(q, 0.0), 1.0)
        return self.compression / (2.0 * math.pi) * math.asin(2.0 * q - 1.0)

    def add(self, value, weight=1.0):
        """Add one value (optionally weighted); returns self."""
        value = _check_number(value, "value")
        weight = _check_number(weight, "weight")
        if weight <= 0:
            raise ValueError(f"weight must be positive, got {weight!r}")
        self._buffer.append([value, weight])
        self._total_weight += weight
        self._sum += value * weight
        self._min = min(self._min, value)
        self._max = max(self._max, value)
        if len(self._buffer) > 10 * self.compression:
            self._compress()
        return self

    def add_many(self, values):
        """Add every value from an iterable; returns self."""
        if values is None or isinstance(values, (str, bytes)):
            raise ValueError(
                "values must be an iterable of numbers, not a string/bytes/None")
        for value in values:
            self.add(value)
        return self

    def _compress(self):
        if not self._buffer:
            return
        points = sorted(self._centroids + self._buffer,
                        key=lambda p: p[0])
        self._buffer = []
        total = self._total_weight
        merged = []
        cluster_mean, cluster_weight = points[0]
        weight_before = 0.0  # weight of finished clusters
        for mean, weight in points[1:]:
            q_start = weight_before / total
            q_end = (weight_before + cluster_weight + weight) / total
            if self._scale(q_end) - self._scale(q_start) <= 1.0:
                new_weight = cluster_weight + weight
                cluster_mean = (cluster_mean * cluster_weight
                                + mean * weight) / new_weight
                cluster_weight = new_weight
            else:
                merged.append([cluster_mean, cluster_weight])
                weight_before += cluster_weight
                cluster_mean, cluster_weight = mean, weight
        merged.append([cluster_mean, cluster_weight])
        self._centroids = merged

    def _centroid_points(self):
        """(quantile, value) anchors: (0, min), centroid centres, (1, max)."""
        self._compress()
        points = [(0.0, self._min)]
        cumulative = 0.0
        for mean, weight in self._centroids:
            centre_q = (cumulative + weight / 2.0) / self._total_weight
            points.append((centre_q, mean))
            cumulative += weight
        points.append((1.0, self._max))
        return points

    def quantile(self, q):
        """Estimated value at quantile ``q`` in [0, 1] (0=min, 1=max)."""
        q = _check_number(q, "q")
        if not 0.0 <= q <= 1.0:
            raise ValueError(f"q must be in [0, 1], got {q!r}")
        if self._total_weight == 0:
            raise ValueError("quantile of an empty t-digest")
        if q == 0.0:
            return self._min
        if q == 1.0:
            return self._max
        points = self._centroid_points()
        for (q0, v0), (q1, v1) in zip(points, points[1:]):
            if q <= q1:
                if q1 == q0:
                    return v1
                return v0 + (v1 - v0) * (q - q0) / (q1 - q0)
        return self._max

    def median(self):
        return self.quantile(0.5)

    def cdf(self, value):
        """Estimated fraction of values <= ``value`` (inverse of quantile)."""
        value = _check_number(value, "value")
        if self._total_weight == 0:
            raise ValueError("cdf of an empty t-digest")
        if value < self._min:
            return 0.0
        if value >= self._max:
            return 1.0
        points = self._centroid_points()
        for (q0, v0), (q1, v1) in zip(points, points[1:]):
            if value <= v1:
                if v1 == v0:
                    return q1
                return q0 + (q1 - q0) * (value - v0) / (v1 - v0)
        return 1.0

    def merge(self, other):
        """Merge another digest into this one; returns self."""
        if not isinstance(other, TDigest):
            raise ValueError(
                f"can only merge a TDigest, got {type(other).__name__}")
        if other._total_weight == 0:
            return self
        other._compress()
        self._buffer.extend([list(c) for c in other._centroids])
        self._total_weight += other._total_weight
        self._sum += other._sum
        self._min = min(self._min, other._min)
        self._max = max(self._max, other._max)
        self._compress()
        return self

    def clear(self):
        self._centroids = []
        self._buffer = []
        self._total_weight = 0.0
        self._sum = 0.0
        self._min = math.inf
        self._max = -math.inf

    def __repr__(self):
        return (f"TDigest(compression={self.compression:g}, "
                f"count={self._total_weight:g}, "
                f"centroids={len(self.centroids)})")
