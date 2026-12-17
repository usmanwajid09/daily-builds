"""Cuckoo filter: approximate set membership with deletion support.

A cuckoo filter stores a short *fingerprint* of each item in one of two
candidate buckets (chosen by hashing the item, and by XOR-ing the first
bucket index with a hash of the fingerprint).  Unlike a Bloom filter it
supports deletion, because removing an item just removes one matching
fingerprint from one of its two buckets.

Lookup checks both candidate buckets: if the fingerprint is absent the
item is definitely not in the set (no false negatives); if it is present
the item is probably in the set (false positives are possible, with a
rate of roughly ``2 * bucket_size / 2**fingerprint_bits``).

Insertion that finds both buckets full *kicks* a random fingerprint out
of one bucket and re-inserts it into its alternate bucket, repeating up
to ``max_kicks`` times (the cuckoo-hashing idea).  If a fingerprint
still cannot be placed it is kept in a small overflow stash that is also
checked on lookup, so an inserted item is never silently lost.

Items may be ``str``, ``int`` or ``bytes``.  Only the standard library
is used.
"""

from __future__ import annotations

import hashlib
import random
from typing import Iterable, List, Union

Item = Union[str, int, bytes]


def _encode(item: Item) -> bytes:
    """Encode a supported item as bytes, with a type tag.

    The tag keeps ``1``, ``"1"`` and ``b"1"`` distinct.
    """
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
        seed.to_bytes(8, "little", signed=False) + data, digest_size=8
    ).digest()
    return int.from_bytes(digest, "little")


class CuckooFilter:
    """Approximate set with insert / contains / delete.

    Parameters
    ----------
    num_buckets:
        Number of buckets; must be a power of two (so the alternate
        bucket can be computed with XOR).  Total capacity is
        ``num_buckets * bucket_size``.
    bucket_size:
        Fingerprint slots per bucket (4 is the usual choice).
    fingerprint_bits:
        Bits per fingerprint.  More bits means fewer false positives
        but more memory: the false-positive rate is about
        ``2 * bucket_size / 2**fingerprint_bits``.
    max_kicks:
        How many cuckoo displacements to attempt before using the
        overflow stash.
    seed:
        Seed for hashing and for the (deterministic) kick choices.
    """

    def __init__(
        self,
        num_buckets: int = 1024,
        bucket_size: int = 4,
        fingerprint_bits: int = 12,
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
        if not isinstance(max_kicks, int) or max_kicks < 1:
            raise ValueError(f"max_kicks must be a positive integer, got {max_kicks!r}")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

        self.num_buckets = num_buckets
        self.bucket_size = bucket_size
        self.fingerprint_bits = fingerprint_bits
        self.max_kicks = max_kicks
        self.seed = seed
        self._buckets: List[List[int]] = [[] for _ in range(num_buckets)]
        self._stash: List[int] = []  # fingerprints that could not be placed
        self._count = 0
        self._rng = random.Random(seed)

    # -- hashing -----------------------------------------------------

    def _fingerprint(self, item: Item) -> int:
        """Non-zero fingerprint of ``item`` (0 would mean 'empty')."""
        mask = (1 << self.fingerprint_bits) - 1
        fp = _hash64(_encode(item), self.seed ^ 0xF17E) & mask
        return fp if fp != 0 else 1

    def _bucket_index(self, item: Item) -> int:
        return _hash64(_encode(item), self.seed) & (self.num_buckets - 1)

    def _alternate(self, index: int, fingerprint: int) -> int:
        """The other candidate bucket for a fingerprint.

        XOR with a hash of the fingerprint makes this its own inverse:
        ``_alternate(_alternate(i, fp), fp) == i``, which is what lets a
        kicked fingerprint find its way to its other bucket without
        knowing the original item.
        """
        offset = _hash64(
            fingerprint.to_bytes(4, "little"), self.seed ^ 0xA17
        ) & (self.num_buckets - 1)
        if offset == 0:
            offset = 1
        return index ^ offset

    def _candidates(self, item: Item) -> tuple[int, int, int]:
        fp = self._fingerprint(item)
        first = self._bucket_index(item)
        return fp, first, self._alternate(first, fp)

    # -- core operations ---------------------------------------------

    def insert(self, item: Item) -> bool:
        """Insert ``item``.  Always returns True (see the stash note)."""
        fp, first, second = self._candidates(item)
        for index in (first, second):
            if len(self._buckets[index]) < self.bucket_size:
                self._buckets[index].append(fp)
                self._count += 1
                return True

        # Both buckets full: kick fingerprints around, cuckoo-style.
        index = self._rng.choice((first, second))
        current = fp
        for _ in range(self.max_kicks):
            bucket = self._buckets[index]
            slot = self._rng.randrange(len(bucket))
            bucket[slot], current = current, bucket[slot]
            index = self._alternate(index, current)
            if len(self._buckets[index]) < self.bucket_size:
                self._buckets[index].append(current)
                self._count += 1
                return True

        # Extremely full filter: keep the displaced fingerprint in the
        # stash rather than losing an inserted item.
        self._stash.append(current)
        self._count += 1
        return True

    def contains(self, item: Item) -> bool:
        """True if ``item`` is probably present; False means definitely not."""
        fp, first, second = self._candidates(item)
        return (
            fp in self._buckets[first]
            or fp in self._buckets[second]
            or fp in self._stash
        )

    def delete(self, item: Item) -> bool:
        """Remove one copy of ``item``; True if a fingerprint was removed.

        Deleting an item that was never inserted can remove a colliding
        fingerprint and cause a false negative for another item, so only
        delete items known to have been inserted.
        """
        fp, first, second = self._candidates(item)
        for index in (first, second):
            if fp in self._buckets[index]:
                self._buckets[index].remove(fp)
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
        """Total fingerprint slots (excluding the overflow stash)."""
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
            f"CuckooFilter(num_buckets={self.num_buckets}, "
            f"bucket_size={self.bucket_size}, "
            f"fingerprint_bits={self.fingerprint_bits}, len={self._count}, "
            f"load_factor={self.load_factor():.3f})"
        )
