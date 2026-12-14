"""Count Sketch streaming frequency estimator (numpy + stdlib only).

Count Sketch (Charikar, Chen & Farach-Colton, 2002) estimates how often
each key occurs in a stream using a fixed-size table instead of one
counter per key.  The table has ``depth`` rows of ``width`` counters.
Each row hashes a key to a bucket and a random sign (+1/-1); an update
adds ``sign * count`` to that bucket in every row.  Collisions from
other keys add noise with mean zero (thanks to the signs), so the
median of ``sign * counter`` over rows is an unbiased, robust estimate
of the key's true frequency — including for decrements, which a plain
Count-Min sketch cannot handle.

Sketches built with the same shape and seed can be merged by adding
their tables, which is how partial counts from parallel workers combine.
"""

from __future__ import annotations

import hashlib

import numpy as np


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


class CountSketch:
    """Fixed-memory frequency estimator for a stream of keys.

    Parameters
    ----------
    width : int
        Counters per row.  Wider means fewer collisions.
    depth : int
        Number of rows (independent hash functions).  The estimate is
        the median across rows, so odd depths are natural.
    seed : int
        Hash seed; sketches must share it (and shape) to be mergeable.
    """

    def __init__(self, width=1024, depth=5, seed=0):
        self.width = _validate_positive_int(width, "width")
        self.depth = _validate_positive_int(depth, "depth")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError(f"seed must be an integer, got {seed!r}")
        self.seed = int(seed)
        self.table_ = np.zeros((self.depth, self.width), dtype=float)
        self.total_count_ = 0.0
        # Keys seen so far, kept only so heavy_hitters() knows which
        # candidates to score.  The frequency table itself is fixed-size.
        self._keys = set()

    # -- hashing -----------------------------------------------------
    @classmethod
    def _normalize_key(cls, key):
        """Canonicalise a key so e.g. ``np.str_('a')`` and ``'a'`` match."""
        if isinstance(key, bool) or key is None or isinstance(key, float):
            raise ValueError(f"keys must be str, int or tuple, got {key!r}")
        if isinstance(key, str):
            return str(key)
        if isinstance(key, (int, np.integer)):
            return int(key)
        if isinstance(key, tuple):
            return tuple(cls._normalize_key(part) for part in key)
        raise ValueError(
            f"keys must be str, int or tuple, got {type(key).__name__}"
        )

    def _hash(self, key, row):
        """Deterministic (bucket, sign) for a normalised ``key`` in ``row``."""
        material = f"{self.seed}:{row}:{type(key).__name__}:{key!r}".encode()
        digest = hashlib.blake2b(material, digest_size=16).digest()
        bucket = int.from_bytes(digest[:8], "little") % self.width
        sign = 1.0 if digest[8] % 2 == 0 else -1.0
        return bucket, sign

    # -- streaming ---------------------------------------------------
    def update(self, key, count=1):
        """Record ``count`` occurrences of ``key`` (may be negative)."""
        if isinstance(count, bool) or not isinstance(
            count, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"count must be a number, got {count!r}")
        if not np.isfinite(count) or count == 0:
            raise ValueError(f"count must be finite and non-zero, got {count}")
        # Normalise/hash first so an invalid key raises before state changes.
        key = self._normalize_key(key)
        placements = [self._hash(key, row) for row in range(self.depth)]
        for row, (bucket, sign) in enumerate(placements):
            self.table_[row, bucket] += sign * float(count)
        self.total_count_ += float(count)
        self._keys.add(key)
        return self

    def update_many(self, keys):
        """Record one occurrence of each key in ``keys``."""
        for key in keys:
            self.update(key)
        return self

    def estimate(self, key):
        """Estimated frequency of ``key`` (median across rows)."""
        key = self._normalize_key(key)
        estimates = []
        for row in range(self.depth):
            bucket, sign = self._hash(key, row)
            estimates.append(sign * self.table_[row, bucket])
        return float(np.median(estimates))

    # -- combining / reporting ---------------------------------------
    def merge(self, other):
        """Return a new sketch combining ``self`` and ``other``.

        Both sketches must have the same width, depth and seed, so
        their buckets line up; neither input is modified.
        """
        if not isinstance(other, CountSketch):
            raise ValueError(
                f"can only merge with another CountSketch, "
                f"got {type(other).__name__}"
            )
        if (self.width, self.depth, self.seed) != (
            other.width, other.depth, other.seed
        ):
            raise ValueError(
                "sketches must share width, depth and seed to merge, got "
                f"({self.width}, {self.depth}, {self.seed}) and "
                f"({other.width}, {other.depth}, {other.seed})"
            )
        merged = CountSketch(width=self.width, depth=self.depth, seed=self.seed)
        merged.table_ = self.table_ + other.table_
        merged.total_count_ = self.total_count_ + other.total_count_
        merged._keys = self._keys | other._keys
        return merged

    def heavy_hitters(self, min_count=None, top_k=None):
        """Keys with the largest estimated frequencies.

        Give ``min_count`` to keep keys estimated at or above it,
        ``top_k`` to keep only the ``top_k`` largest, or both.  With
        neither, keys estimated at >= 1% of the total count are kept.
        Returns a list of ``(key, estimate)`` sorted by estimate,
        descending.
        """
        if min_count is not None and not np.isfinite(min_count):
            raise ValueError(f"min_count must be finite, got {min_count}")
        if top_k is not None:
            top_k = _validate_positive_int(top_k, "top_k")
        if min_count is None and top_k is None:
            min_count = 0.01 * self.total_count_
        scored = [(key, self.estimate(key)) for key in self._keys]
        if min_count is not None:
            scored = [pair for pair in scored if pair[1] >= min_count]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        if top_k is not None:
            scored = scored[:top_k]
        return scored

    def __len__(self):
        """Number of distinct keys seen (candidates, not table size)."""
        return len(self._keys)
