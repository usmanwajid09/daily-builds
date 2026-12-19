"""HyperLogLog: approximate distinct-count (cardinality) in tiny memory.

Each item is hashed to 64 bits; the first ``precision`` bits pick one
of ``m = 2**precision`` registers and the register keeps the longest
run of leading zeros seen in the remaining bits (plus one). The
harmonic mean of ``2**-register`` over all registers estimates the
cardinality, with LinearCounting correction for small cardinalities.
Relative standard error is about ``1.04 / sqrt(m)`` -- precision 14
(16 KiB of registers) gives roughly 0.8%.
"""

import hashlib
import math

import numpy as np


def _check_item(item):
    if item is None:
        raise ValueError("item must not be None")
    return item


class HyperLogLog:
    """Approximate distinct-element counter."""

    def __init__(self, precision=14, seed=0):
        if (isinstance(precision, bool) or not isinstance(precision, int)
                or not 4 <= precision <= 18):
            raise ValueError(
                f"precision must be an integer in [4, 18], got {precision!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        self.precision = precision
        self.seed = seed
        self.m = 1 << precision
        self._registers = np.zeros(self.m, dtype=np.uint8)
        self._total = 0

    @property
    def total(self):
        """Total items added (including duplicates)."""
        return self._total

    @property
    def relative_error(self):
        """Approximate relative standard error, 1.04 / sqrt(m)."""
        return 1.04 / math.sqrt(self.m)

    @property
    def registers(self):
        """A copy of the register array."""
        return self._registers.copy()

    def _hash64(self, item):
        if isinstance(item, bytes):
            payload = item
        elif isinstance(item, str):
            payload = item.encode("utf-8")
        else:
            payload = repr(item).encode("utf-8")
        digest = hashlib.blake2b(
            payload, digest_size=8, person=b"hyperlog",
            salt=(self.seed % (2 ** 64)).to_bytes(8, "little")).digest()
        return int.from_bytes(digest, "big")

    def add(self, item):
        """Add one item; duplicates have no effect beyond the first."""
        _check_item(item)
        h = self._hash64(item)
        index = h >> (64 - self.precision)
        rest = (h << self.precision) & ((1 << 64) - 1)
        # rho = position of first 1-bit in the remaining bits, 1-based.
        rho = 64 - rest.bit_length() + 1 if rest else 64 - self.precision + 1
        if rho > self._registers[index]:
            self._registers[index] = rho
        self._total += 1
        return self

    def add_many(self, items):
        """Add every item from an iterable; returns self."""
        if items is None or isinstance(items, (str, bytes)):
            raise ValueError(
                "items must be an iterable of items, not a string/bytes/None")
        for item in items:
            self.add(item)
        return self

    def _alpha(self):
        m = self.m
        if m == 16:
            return 0.673
        if m == 32:
            return 0.697
        if m == 64:
            return 0.709
        return 0.7213 / (1.0 + 1.079 / m)

    def estimate(self):
        """Estimated number of distinct items added (float)."""
        m = self.m
        indicator = float(np.sum(2.0 ** (-self._registers.astype(np.float64))))
        raw = self._alpha() * m * m / indicator
        zeros = int(np.count_nonzero(self._registers == 0))
        if raw <= 2.5 * m and zeros > 0:
            # Small range: LinearCounting is far more accurate.
            return m * math.log(m / zeros)
        if raw > (1 << 64) / 30.0:
            # Large range correction for 64-bit hashes.
            return -(1 << 64) * math.log(1.0 - raw / (1 << 64))
        return raw

    # Familiar alias.
    cardinality = estimate

    def merge(self, other):
        """Union another sketch into this one (same precision/seed)."""
        if not isinstance(other, HyperLogLog):
            raise ValueError(
                f"can only merge a HyperLogLog, got {type(other).__name__}")
        if (other.precision, other.seed) != (self.precision, self.seed):
            raise ValueError(
                "sketches must share precision and seed to merge "
                f"(p={self.precision} seed={self.seed} vs "
                f"p={other.precision} seed={other.seed})")
        np.maximum(self._registers, other._registers, out=self._registers)
        self._total += other._total
        return self

    def clear(self):
        """Reset all registers to zero."""
        self._registers[:] = 0
        self._total = 0

    def __repr__(self):
        return (f"HyperLogLog(precision={self.precision}, seed={self.seed}, "
                f"total={self._total}, estimate={self.estimate():.1f})")
