"""HeavyKeeper: top-k heavy hitters in a stream, tiny memory.

A ``depth`` x ``width`` array of buckets, each holding a fingerprint
and a counter. When an item hashes to a bucket holding a *different*
fingerprint, the bucket counter is decremented with probability
``decay ** -count`` (exponential decay): cold items get evicted
quickly, while a true heavy hitter's large counter makes it almost
impossible to dislodge. Items whose estimated count reaches the
current top-k threshold are tracked as candidates. Unlike Count-Min,
counters here are not inflated by collisions -- if anything they
slightly undercount under heavy contention.
"""

import hashlib
import math
import random


def _check_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _check_item(item):
    if item is None:
        raise ValueError("item must not be None")
    return item


def _fingerprint(item):
    if isinstance(item, bytes):
        payload = item
    elif isinstance(item, str):
        payload = item.encode("utf-8")
    else:
        payload = repr(item).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8,
                             person=b"heavykee").digest()
    return int.from_bytes(digest, "little")


class HeavyKeeper:
    """Approximate top-k frequent-items tracker for streams."""

    def __init__(self, k=10, width=1024, depth=4, decay=1.08, seed=0):
        self.k = _check_positive_int(k, "k")
        self.width = _check_positive_int(width, "width")
        self.depth = _check_positive_int(depth, "depth")
        if (isinstance(decay, bool) or not isinstance(decay, (int, float))
                or not math.isfinite(decay) or decay <= 1.0):
            raise ValueError(
                f"decay must be a finite number > 1, got {decay!r}")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        self.decay = float(decay)
        self.seed = seed
        self._rng = random.Random(seed)
        # buckets[row][col] = [fingerprint or None, count]
        self._buckets = [[[None, 0] for _ in range(width)]
                         for _ in range(depth)]
        self._candidates = {}  # item -> last estimated count
        self._total = 0

    @property
    def total(self):
        """Total items added."""
        return self._total

    def _columns(self, fingerprint):
        # Double hashing: derive a column per row from one fingerprint.
        a = fingerprint & 0xFFFFFFFF
        b = (fingerprint >> 32) | 1
        return [(a + row * b) % self.width for row in range(self.depth)]

    def add(self, item, count=1):
        """Record ``count`` occurrences of ``item``; returns its estimate."""
        _check_item(item)
        _check_positive_int(count, "count")
        fingerprint = _fingerprint(item)
        columns = self._columns(fingerprint)
        for _ in range(count):
            for row, col in enumerate(columns):
                bucket = self._buckets[row][col]
                if bucket[0] is None:
                    bucket[0], bucket[1] = fingerprint, 1
                elif bucket[0] == fingerprint:
                    bucket[1] += 1
                elif self._rng.random() < self.decay ** (-bucket[1]):
                    bucket[1] -= 1
                    if bucket[1] == 0:
                        bucket[0], bucket[1] = fingerprint, 1
            self._total += 1
        estimate = self.estimate(item)
        if estimate > 0:
            self._candidates[item] = estimate
            if len(self._candidates) > max(20 * self.k, 100):
                self._prune()
        return estimate

    # Familiar alias.
    update = add

    def add_many(self, items):
        """Add every item from an iterable; returns self."""
        if items is None or isinstance(items, (str, bytes)):
            raise ValueError(
                "items must be an iterable of items, not a string/bytes/None")
        for item in items:
            self.add(item)
        return self

    def estimate(self, item):
        """Estimated count of ``item`` (0 if it holds no bucket)."""
        _check_item(item)
        fingerprint = _fingerprint(item)
        best = 0
        for row, col in enumerate(self._columns(fingerprint)):
            bucket = self._buckets[row][col]
            if bucket[0] == fingerprint:
                best = max(best, bucket[1])
        return best

    def _prune(self):
        """Drop candidates that no longer hold buckets / rank low."""
        refreshed = {}
        for item in self._candidates:
            est = self.estimate(item)
            if est > 0:
                refreshed[item] = est
        ranked = sorted(refreshed.items(),
                        key=lambda kv: (-kv[1], str(kv[0])))
        self._candidates = dict(ranked[:max(10 * self.k, 50)])

    def top(self, k=None):
        """The top-``k`` (item, estimated count) pairs, heaviest first."""
        if k is None:
            k = self.k
        _check_positive_int(k, "k")
        refreshed = []
        for item in self._candidates:
            est = self.estimate(item)
            if est > 0:
                refreshed.append((item, est))
        refreshed.sort(key=lambda kv: (-kv[1], str(kv[0])))
        return refreshed[:k]

    def clear(self):
        self._buckets = [[[None, 0] for _ in range(self.width)]
                         for _ in range(self.depth)]
        self._candidates = {}
        self._total = 0

    def __repr__(self):
        return (f"HeavyKeeper(k={self.k}, width={self.width}, "
                f"depth={self.depth}, decay={self.decay}, "
                f"total={self._total})")
