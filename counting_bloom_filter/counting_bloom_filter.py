"""Counting Bloom filter: a Bloom filter that supports deletion.

Instead of bits, each slot holds a small counter.  Adding an item
increments its ``k`` counters, removing decrements them, and the
minimum counter estimates how many times the item was added.  Hash
positions come from double hashing over a SHA-256 digest, so items
can be strings, bytes, or ints.
"""

import hashlib
import math


class CountingBloomFilter:
    """Probabilistic set membership with counts and deletion.

    Parameters
    ----------
    capacity : int
        Expected number of distinct items.
    error_rate : float
        Target false-positive probability at ``capacity`` items,
        in (0, 1).  The counter array size and hash count are
        derived from ``capacity`` and ``error_rate``.
    """

    def __init__(self, capacity=1000, error_rate=0.01):
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise ValueError("capacity must be an integer")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if isinstance(error_rate, bool) or not isinstance(error_rate, (int, float)):
            raise ValueError("error_rate must be a real number")
        if not math.isfinite(error_rate) or not 0 < error_rate < 1:
            raise ValueError("error_rate must be between 0 and 1 (exclusive)")
        self.capacity = capacity
        self.error_rate = float(error_rate)
        # Optimal m and k for the requested capacity / error rate.
        self.size = max(
            8, math.ceil(-capacity * math.log(error_rate) / (math.log(2) ** 2))
        )
        self.num_hashes = max(1, round(self.size / capacity * math.log(2)))
        self._counters = [0] * self.size
        self._total = 0  # net number of item instances stored

    # -------------------------------------------------------------- hashing
    @staticmethod
    def _to_bytes(item):
        if item is None:
            raise ValueError("item must not be None")
        if isinstance(item, bytes):
            return item
        if isinstance(item, str):
            return item.encode("utf-8")
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError("item must be a str, bytes, or int")
        return str(item).encode("utf-8")

    def _positions(self, item):
        digest = hashlib.sha256(self._to_bytes(item)).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:16], "big") or 1  # odd step avoids cycles
        return [(h1 + i * h2) % self.size for i in range(self.num_hashes)]

    @staticmethod
    def _validate_count(count):
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError("count must be an integer")
        if count <= 0:
            raise ValueError("count must be positive")

    # ------------------------------------------------------------- mutation
    def add(self, item, count=1):
        """Add ``item`` (``count`` times)."""
        self._validate_count(count)
        for position in self._positions(item):
            self._counters[position] += count
        self._total += count
        return self

    def remove(self, item, count=1):
        """Remove ``count`` instances of ``item``.

        Raises ``ValueError`` if the item is (probably) not present
        that many times -- removing absent items would corrupt the
        counters of items that share its positions.
        """
        self._validate_count(count)
        positions = self._positions(item)
        estimate = min(self._counters[p] for p in positions)
        if estimate < count:
            raise ValueError(
                f"cannot remove {count} instance(s): item appears to be "
                f"present only {estimate} time(s)"
            )
        for position in positions:
            self._counters[position] -= count
        self._total -= count
        return self

    # ---------------------------------------------------------------- query
    def count_estimate(self, item):
        """Estimate how many times ``item`` was added (never under-counts
        an item that was added and not removed, barring hash collisions
        from removals of other items)."""
        return min(self._counters[p] for p in self._positions(item))

    def __contains__(self, item):
        return self.count_estimate(item) > 0

    def __len__(self):
        """Net number of item instances stored (adds minus removes)."""
        return self._total

    @property
    def fill_ratio(self):
        """Fraction of counters that are non-zero."""
        nonzero = sum(1 for c in self._counters if c > 0)
        return nonzero / self.size

    def false_positive_rate(self):
        """Estimated current false-positive probability.

        ``(fraction of non-zero counters) ** num_hashes`` -- the chance
        that all of an absent item's counters were set by other items.
        """
        return self.fill_ratio ** self.num_hashes
