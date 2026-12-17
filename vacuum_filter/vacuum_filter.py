"""Vacuum filter: a cuckoo-style filter tuned for locality and load.

The vacuum filter (Wang et al., 2019) improves on the cuckoo filter in
two ways, both implemented here:

* **Restricted alternate range.**  A fingerprint's alternate bucket is
  within ``alt_range`` buckets of its first bucket (instead of anywhere
  in the table), so both candidate buckets usually sit in the same
  region of memory and lookups touch fewer cache lines.  ``alt_range``
  is a power of two; a larger range spreads fingerprints more evenly
  (higher achievable load), a smaller range gives better locality.
* **Semi-sorted, load-aware buckets.**  Fingerprints inside a bucket are
  kept sorted, and insertion prefers the less-loaded of the two
  candidate buckets before resorting to cuckoo kicks.  This lets the
  filter reach high load factors before kicks start failing.

As with a cuckoo filter, only fingerprints are stored, deletion removes
one matching fingerprint, there are no false negatives, and the
false-positive rate is about ``2 * bucket_size / 2**fingerprint_bits``.
A fingerprint that cannot be placed after ``max_kicks`` displacements
goes to a small overflow stash that lookups also check, so inserted
items are never silently lost.

Items may be ``str``, ``int`` or ``bytes``.  Only the standard library
is used.
"""

from __future__ import annotations

import bisect
import hashlib
import random
from typing import Iterable, List, Tuple, Union

Item = Union[str, int, bytes]


def _encode(item: Item) -> bytes:
    if isinstance(item, bool) or not isinstance(item, (str, int, bytes)):
        raise ValueError(
            f"item must be str, int or bytes, got {type(item).__name__}"
        )
    if isinstance(item, str):
        if not item:
            raise ValueError("item must not be an empty string")
        return b"s:" + item.encode("utf-8")
    if isinstance(item, bytes):
        if not item:
            raise ValueError("item must not be empty bytes")
        return b"b:" + item
    return b"i:" + str(item).encode("ascii")


def _hash64(data: bytes, seed: int) -> int:
    digest = hashlib.blake2b(
        seed.to_bytes(8, "little") + data, digest_size=8
    ).digest()
    return int.from_bytes(digest, "little")


class VacuumFilter:
    """Approximate set with insert / contains / delete.

    Parameters
    ----------
    num_buckets:
        Number of buckets; must be a power of two.  Capacity is
        ``num_buckets * bucket_size``.
    bucket_size:
        Fingerprint slots per bucket.
    fingerprint_bits:
        Bits per fingerprint; false-positive rate is about
        ``2 * bucket_size / 2**fingerprint_bits``.
    alt_range:
        Alternate buckets lie within this many buckets of the first
        bucket.  Must be a power of two between 2 and ``num_buckets``;
        the default is ``min(256, num_buckets)`` -- a large range for
        even spreading while still bounding the lookup footprint.
    max_kicks:
        Cuckoo displacements to attempt before using the overflow stash.
    seed:
        Seed for hashing and kick choices (deterministic).
    """

    def __init__(
        self,
        num_buckets: int = 1024,
        bucket_size: int = 4,
        fingerprint_bits: int = 12,
        alt_range: int | None = None,
        max_kicks: int = 500,
        seed: int = 0,
    ) -> None:
        if not isinstance(num_buckets, int) or isinstance(num_buckets, bool):
            raise ValueError("num_buckets must be an integer")
        if num_buckets < 4 or num_buckets & (num_buckets - 1):
            raise ValueError(
                f"num_buckets must be a power of two >= 4, got {num_buckets}"
            )
        if not isinstance(bucket_size, int) or not 1 <= bucket_size <= 16:
            raise ValueError(
                f"bucket_size must be an integer in [1, 16], got {bucket_size!r}"
            )
        if not isinstance(fingerprint_bits, int) or not 4 <= fingerprint_bits <= 16:
            raise ValueError(
                "fingerprint_bits must be an integer in [4, 16], "
                f"got {fingerprint_bits!r}"
            )
        if alt_range is None:
            alt_range = min(256, num_buckets)
        if (
            not isinstance(alt_range, int)
            or isinstance(alt_range, bool)
            or alt_range < 2
            or alt_range > num_buckets
            or alt_range & (alt_range - 1)
        ):
            raise ValueError(
                "alt_range must be a power of two in [2, num_buckets], "
                f"got {alt_range!r}"
            )
        if not isinstance(max_kicks, int) or max_kicks < 1:
            raise ValueError(f"max_kicks must be a positive integer, got {max_kicks!r}")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

        self.num_buckets = num_buckets
        self.bucket_size = bucket_size
        self.fingerprint_bits = fingerprint_bits
        self.alt_range = alt_range
        self.max_kicks = max_kicks
        self.seed = seed
        self._buckets: List[List[int]] = [[] for _ in range(num_buckets)]
        self._stash: List[int] = []
        self._count = 0
        self._rng = random.Random(seed)

    # -- hashing -----------------------------------------------------

    def _fingerprint(self, item: Item) -> int:
        mask = (1 << self.fingerprint_bits) - 1
        fp = _hash64(_encode(item), self.seed ^ 0x9AC0) & mask
        return fp if fp != 0 else 1

    def _alternate(self, index: int, fingerprint: int) -> int:
        """Alternate bucket, within ``alt_range`` of ``index``.

        XOR with an offset smaller than ``alt_range`` keeps both buckets
        in the same aligned block of ``alt_range`` buckets, and is its
        own inverse, so a kicked fingerprint can find its other bucket.
        """
        offset = _hash64(
            fingerprint.to_bytes(4, "little"), self.seed ^ 0xA17
        ) & (self.alt_range - 1)
        if offset == 0:
            offset = 1
        return index ^ offset

    def _candidates(self, item: Item) -> Tuple[int, int, int]:
        fp = self._fingerprint(item)
        first = _hash64(_encode(item), self.seed) & (self.num_buckets - 1)
        return fp, first, self._alternate(first, fp)

    def _place(self, index: int, fingerprint: int) -> bool:
        """Insert into a bucket keeping it sorted; False if full."""
        bucket = self._buckets[index]
        if len(bucket) >= self.bucket_size:
            return False
        bisect.insort(bucket, fingerprint)
        return True

    # -- core operations ---------------------------------------------

    def insert(self, item: Item) -> bool:
        """Insert ``item``, preferring the less-loaded candidate bucket."""
        fp, first, second = self._candidates(item)
        # Load-aware choice first (the vacuum-filter trick): only kick
        # when both candidate buckets are completely full.
        order = sorted((first, second), key=lambda i: len(self._buckets[i]))
        for index in order:
            if self._place(index, fp):
                self._count += 1
                return True

        index = order[0]
        current = fp
        for _ in range(self.max_kicks):
            bucket = self._buckets[index]
            slot = self._rng.randrange(len(bucket))
            evicted = bucket.pop(slot)
            bisect.insort(bucket, current)
            current = evicted
            index = self._alternate(index, current)
            if self._place(index, current):
                self._count += 1
                return True

        self._stash.append(current)
        self._count += 1
        return True

    def contains(self, item: Item) -> bool:
        """True if ``item`` is probably present; False means definitely not."""
        fp, first, second = self._candidates(item)
        for index in (first, second):
            bucket = self._buckets[index]
            pos = bisect.bisect_left(bucket, fp)
            if pos < len(bucket) and bucket[pos] == fp:
                return True
        return fp in self._stash

    def delete(self, item: Item) -> bool:
        """Remove one copy of ``item``; True if a fingerprint was removed.

        Only delete items known to have been inserted: deleting a
        false positive can remove another item's fingerprint.
        """
        fp, first, second = self._candidates(item)
        for index in (first, second):
            bucket = self._buckets[index]
            pos = bisect.bisect_left(bucket, fp)
            if pos < len(bucket) and bucket[pos] == fp:
                bucket.pop(pos)
                self._count -= 1
                return True
        if fp in self._stash:
            self._stash.remove(fp)
            self._count -= 1
            return True
        return False

    def insert_many(self, items: Iterable[Item]) -> int:
        """Insert every item in ``items``; returns how many were inserted."""
        if isinstance(items, (str, bytes)):
            raise ValueError("items must be an iterable of items, not a single item")
        count = 0
        for item in items:
            self.insert(item)
            count += 1
        return count

    def clear(self) -> None:
        self._buckets = [[] for _ in range(self.num_buckets)]
        self._stash = []
        self._count = 0

    # -- reporting ---------------------------------------------------

    @property
    def capacity(self) -> int:
        return self.num_buckets * self.bucket_size

    @property
    def stash_size(self) -> int:
        return len(self._stash)

    def load_factor(self) -> float:
        """Fraction of bucket slots occupied, in [0, 1]."""
        occupied = sum(len(bucket) for bucket in self._buckets)
        return occupied / self.capacity

    def false_positive_estimate(self) -> float:
        """Approximate false-positive probability for a non-member."""
        return min(1.0, 2 * self.bucket_size / (1 << self.fingerprint_bits))

    def __contains__(self, item: Item) -> bool:
        return self.contains(item)

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        return (
            f"VacuumFilter(num_buckets={self.num_buckets}, "
            f"bucket_size={self.bucket_size}, "
            f"fingerprint_bits={self.fingerprint_bits}, "
            f"alt_range={self.alt_range}, len={self._count}, "
            f"load_factor={self.load_factor():.3f})"
        )
