"""Count-Min Sketch: approximate frequency counts in fixed memory.

A ``depth`` x ``width`` table of counters. Each item hashes to one
counter per row; updating increments all of them and estimating takes
the minimum, so collisions can only inflate a count, never deflate it.
With width = ceil(e / epsilon) and depth = ceil(ln(1 / delta)) the
estimate exceeds the true count by more than ``epsilon * total`` with
probability at most ``delta``.
"""

import hashlib
import math

import numpy as np


def _check_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _check_item(item):
    if item is None:
        raise ValueError("item must not be None")
    return item


def _hash64(seed, row, item):
    """Deterministic 64-bit hash of (seed, row, item)."""
    if isinstance(item, bytes):
        payload = item
    elif isinstance(item, str):
        payload = item.encode("utf-8")
    else:
        payload = repr(item).encode("utf-8")
    digest = hashlib.blake2b(
        payload, digest_size=8, person=b"cmsketch",
        salt=(seed % (2 ** 64)).to_bytes(8, "little"),
        key=row.to_bytes(8, "little"),
    ).digest()
    return int.from_bytes(digest, "little")


class CountMinSketch:
    """Approximate stream frequency counter."""

    def __init__(self, width=2048, depth=5, seed=0):
        self.width = _check_positive_int(width, "width")
        self.depth = _check_positive_int(depth, "depth")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        self.seed = seed
        self._table = np.zeros((depth, width), dtype=np.int64)
        self._total = 0

    @classmethod
    def from_error(cls, epsilon, delta, seed=0):
        """Size a sketch for additive error ``epsilon * total`` w.p. 1-delta."""
        for name, value in (("epsilon", epsilon), ("delta", delta)):
            if (isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value) or not 0 < value < 1):
                raise ValueError(
                    f"{name} must be a number in (0, 1), got {value!r}")
        width = math.ceil(math.e / epsilon)
        depth = math.ceil(math.log(1.0 / delta))
        return cls(width=width, depth=depth, seed=seed)

    @property
    def total(self):
        """Total number of increments applied."""
        return self._total

    @property
    def epsilon(self):
        """Additive error factor implied by the width (e / width)."""
        return math.e / self.width

    @property
    def delta(self):
        """Failure probability implied by the depth (exp(-depth))."""
        return math.exp(-self.depth)

    def _columns(self, item):
        return [_hash64(self.seed, row, item) % self.width
                for row in range(self.depth)]

    def update(self, item, count=1, conservative=False):
        """Record ``count`` occurrences of ``item``; returns new estimate.

        With ``conservative=True`` only the smallest counters are raised
        (to at least ``estimate + count``), which reduces collision
        inflation for cold items sharing counters with hot ones.
        """
        _check_item(item)
        _check_positive_int(count, "count")
        columns = self._columns(item)
        if conservative:
            current = min(int(self._table[row, col])
                          for row, col in enumerate(columns))
            target = current + count
            for row, col in enumerate(columns):
                if self._table[row, col] < target:
                    self._table[row, col] = target
        else:
            for row, col in enumerate(columns):
                self._table[row, col] += count
        self._total += count
        return self.estimate(item)

    # Familiar alias.
    add = update

    def estimate(self, item):
        """Estimated count of ``item`` (never below the true count)."""
        _check_item(item)
        return min(int(self._table[row, col])
                   for row, col in enumerate(self._columns(item)))

    def frequency(self, item):
        """Estimated share of the stream made up by ``item`` (0..1)."""
        if self._total == 0:
            return 0.0
        return self.estimate(item) / self._total

    def merge(self, other):
        """Add another sketch's counters into this one (same shape/seed)."""
        if not isinstance(other, CountMinSketch):
            raise ValueError(
                f"can only merge a CountMinSketch, got {type(other).__name__}")
        if (other.width, other.depth, other.seed) != (
                self.width, self.depth, self.seed):
            raise ValueError(
                "sketches must share width, depth and seed to merge "
                f"({self.width}x{self.depth} seed={self.seed} vs "
                f"{other.width}x{other.depth} seed={other.seed})")
        self._table += other._table
        self._total += other._total
        return self

    def clear(self):
        """Reset all counters to zero."""
        self._table[:] = 0
        self._total = 0

    def __repr__(self):
        return (f"CountMinSketch(width={self.width}, depth={self.depth}, "
                f"seed={self.seed}, total={self._total})")
