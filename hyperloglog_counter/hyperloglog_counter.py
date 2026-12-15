"""HyperLogLog cardinality estimator.

Estimates the number of distinct items in a stream using ``2 ** p``
one-byte registers -- a few kilobytes for millions of distinct items,
with a standard error of about ``1.04 / sqrt(2 ** p)``.  Includes the
small-range (linear counting) correction so small cardinalities are
accurate too, and registers merge by taking element-wise maxima, so
counters from shards combine exactly.
"""

import hashlib
import math


class HyperLogLog:
    """Estimate distinct-item counts from a stream.

    Parameters
    ----------
    p : int
        Precision, 4..18.  Uses ``2 ** p`` registers; p=12 (4096
        registers) gives roughly 1.6% standard error.
    """

    _ALPHA = {16: 0.673, 32: 0.697, 64: 0.709}

    def __init__(self, p=12):
        if isinstance(p, bool) or not isinstance(p, int):
            raise ValueError("p must be an integer")
        if not 4 <= p <= 18:
            raise ValueError("p must be between 4 and 18 inclusive")
        self.p = p
        self.m = 1 << p
        self._registers = bytearray(self.m)

    # ------------------------------------------------------------------ add
    @staticmethod
    def _hash64(item):
        if item is None:
            raise ValueError("item must not be None")
        if isinstance(item, bytes):
            data = item
        elif isinstance(item, str):
            data = item.encode("utf-8")
        elif isinstance(item, bool) or not isinstance(item, int):
            raise ValueError("item must be a str, bytes, or int")
        else:
            data = str(item).encode("utf-8")
        return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")

    def add(self, item):
        """Add one item (duplicates have no effect on the estimate)."""
        hashed = self._hash64(item)
        index = hashed >> (64 - self.p)
        remaining = hashed & ((1 << (64 - self.p)) - 1)
        width = 64 - self.p
        # rho = position of the first 1-bit in the remaining bits.
        rho = width - remaining.bit_length() + 1 if remaining else width + 1
        if rho > self._registers[index]:
            self._registers[index] = rho
        return self

    def add_many(self, items):
        """Add every item from an iterable."""
        try:
            iterator = iter(items)
        except TypeError:
            raise ValueError("items must be an iterable") from None
        for item in iterator:
            self.add(item)
        return self

    def merge(self, other):
        """Merge another HyperLogLog with the same ``p`` (in place)."""
        if not isinstance(other, HyperLogLog):
            raise ValueError("can only merge another HyperLogLog")
        if other.p != self.p:
            raise ValueError(
                f"cannot merge HyperLogLog with p={other.p} into p={self.p}"
            )
        for i, value in enumerate(other._registers):
            if value > self._registers[i]:
                self._registers[i] = value
        return self

    # ---------------------------------------------------------------- query
    @property
    def registers(self):
        """A copy of the register array (list of ints, length ``2 ** p``)."""
        return list(self._registers)

    @property
    def standard_error(self):
        """Approximate relative standard error, ``1.04 / sqrt(m)``."""
        return 1.04 / math.sqrt(self.m)

    def estimate(self):
        """Estimated number of distinct items added (float)."""
        m = self.m
        alpha = self._ALPHA.get(m, 0.7213 / (1.0 + 1.079 / m))
        harmonic = sum(2.0 ** -register for register in self._registers)
        raw = alpha * m * m / harmonic
        zeros = self._registers.count(0)
        if raw <= 2.5 * m and zeros > 0:
            # Small range: linear counting is far more accurate here.
            return m * math.log(m / zeros)
        if raw > (1 << 64) / 30.0:
            # Large range correction for 64-bit hashes.
            return -(1 << 64) * math.log(1.0 - raw / (1 << 64))
        return raw

    def count(self):
        """Estimated distinct count, rounded to the nearest int."""
        return int(round(self.estimate()))
