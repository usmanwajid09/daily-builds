"""Count-Min Sketch for streaming frequency estimation.

A ``depth x width`` table of counters. Each item is hashed once per
row (SHA-256 with a per-row seed) and the corresponding counters are
incremented; the frequency estimate is the minimum over rows, so the
estimate never under-counts and over-counts by at most ``epsilon * N``
with probability ``1 - delta`` when ``width = ceil(e / epsilon)`` and
``depth = ceil(ln(1 / delta))``.

Sketches with identical dimensions and seed can be merged by adding
their tables, which is how partial counts from parallel shards combine.
Optional conservative update only increments counters that currently
hold the row minimum, tightening estimates on skewed streams.
"""

from __future__ import annotations

import hashlib
import math

__all__ = ["CountMinSketch"]


def _check_positive_int(value, what):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{what} must be a positive int, got {value!r}")
    return value


def _item_bytes(item):
    if isinstance(item, str):
        return item.encode("utf-8")
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, int) and not isinstance(item, bool):
        return f"int:{item}".encode("utf-8")
    raise ValueError(f"item must be str, bytes, or int, got {type(item).__name__}")


class CountMinSketch:
    """Count-Min Sketch with merge and optional conservative update."""

    def __init__(self, width=2000, depth=5, seed=0, conservative=False):
        self.width = _check_positive_int(width, "width")
        self.depth = _check_positive_int(depth, "depth")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an int, got {seed!r}")
        if not isinstance(conservative, bool):
            raise ValueError(f"conservative must be a bool, got {conservative!r}")
        self.seed = seed
        self.conservative = conservative
        self._table = [[0] * self.width for _ in range(self.depth)]
        self._total = 0

    @classmethod
    def from_error_bounds(cls, epsilon, delta, seed=0, conservative=False):
        """Size the sketch for additive error epsilon*N w.p. 1-delta."""
        for name, value in (("epsilon", epsilon), ("delta", delta)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be a number in (0, 1), got {value!r}")
        width = math.ceil(math.e / epsilon)
        depth = math.ceil(math.log(1.0 / delta))
        return cls(width=width, depth=depth, seed=seed, conservative=conservative)

    @property
    def total(self) -> int:
        """Total increments applied (N in the error bound)."""
        return self._total

    @property
    def epsilon(self) -> float:
        return math.e / self.width

    @property
    def delta(self) -> float:
        return math.exp(-self.depth)

    def _columns(self, item):
        payload = _item_bytes(item)
        columns = []
        for row in range(self.depth):
            digest = hashlib.sha256(
                f"{self.seed}:{row}:".encode("utf-8") + payload
            ).digest()
            columns.append(int.from_bytes(digest[:8], "big") % self.width)
        return columns

    def add(self, item, count=1):
        """Record ``count`` occurrences of ``item``; returns new estimate."""
        _check_positive_int(count, "count")
        columns = self._columns(item)
        if self.conservative:
            current_min = min(self._table[row][columns[row]] for row in range(self.depth))
            for row in range(self.depth):
                if self._table[row][columns[row]] == current_min:
                    self._table[row][columns[row]] += count
        else:
            for row in range(self.depth):
                self._table[row][columns[row]] += count
        self._total += count
        return self.estimate(item)

    def add_many(self, items):
        if isinstance(items, (str, bytes)):
            raise ValueError("items must be an iterable of items, not a single string")
        try:
            iterator = iter(items)
        except TypeError:
            raise ValueError("items must be an iterable") from None
        for item in iterator:
            self.add(item)
        return self

    def estimate(self, item) -> int:
        """Estimated frequency of ``item`` (never below the true count)."""
        columns = self._columns(item)
        return min(self._table[row][columns[row]] for row in range(self.depth))

    def error_bound(self) -> float:
        """Additive over-count bound epsilon*N (holds w.p. 1-delta)."""
        return self.epsilon * self._total

    def merge(self, other):
        """Add another sketch's counters into this one (same shape/seed)."""
        if not isinstance(other, CountMinSketch):
            raise ValueError(f"can only merge CountMinSketch, got {type(other).__name__}")
        if (self.width, self.depth, self.seed) != (other.width, other.depth, other.seed):
            raise ValueError(
                "sketches must share width, depth, and seed to merge "
                f"({self.width}x{self.depth} seed={self.seed} vs "
                f"{other.width}x{other.depth} seed={other.seed})"
            )
        for row in range(self.depth):
            mine, theirs = self._table[row], other._table[row]
            for col in range(self.width):
                mine[col] += theirs[col]
        self._total += other._total
        return self

    def table_snapshot(self):
        """Deep copy of the counter table (for inspection/tests)."""
        return [row[:] for row in self._table]
