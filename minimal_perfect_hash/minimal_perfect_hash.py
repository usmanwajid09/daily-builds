"""Minimal perfect hash function via CHD-style displacement search.

A (minimal) perfect hash function maps a fixed set of ``n`` keys
bijectively onto ``0 .. n-1`` -- exactly one slot per key, no wasted
space, no collisions.  It is the classic way to build a static lookup
table (e.g. keywords of a language, a fixed dictionary) where the value
array is indexed directly by ``hash(key)``.

Construction here follows the CHD idea (Belazzougui, Botelho & Dietzfelbinger,
2009): keys are split into buckets of average size ``avg_bucket_size``
(lambda).  Buckets are placed largest-first; for each bucket we search a
small integer *displacement* ``d`` such that the positions

    pos(key) = mix(hash(key) XOR d * C) mod n

are all distinct and land on still-free slots.  Only the displacement
per bucket needs to be stored (a few bits per key in total), plus the
hash seed.  One deviation from textbook CHD: instead of the linear
``(h + d * g) mod table_size`` placement (which only has ``table_size``
distinct trials and needs a table larger than ``n``), the displacement
re-seeds a strong integer mixer, giving unlimited pseudo-random trials.
That is what makes a truly *minimal* table (load factor exactly 1.0)
practical with this simple search: the last, smallest buckets may need
many trials because almost every slot is taken, but a size-1 bucket
succeeds with probability ``free / n`` per trial, so it still finishes.

Lookup recomputes the bucket, reads its displacement, and mixes.  For a
key that was not in the construction set the result is some value in
``0 .. n-1`` (meaningless, as with any perfect hash function) -- pair it
with a fingerprint check if you need membership.  Items may be ``str``,
``int`` or ``bytes``.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, List, Optional, Sequence, Tuple, Union

Item = Union[str, int, bytes]

_MASK64 = (1 << 64) - 1
_DISPLACEMENT_MULTIPLIER = 0xD1B54A32D192ED03
_MAX_DISPLACEMENT = 5_000_000
_MAX_SEEDS = 20


def _encode(item: Item) -> bytes:
    if isinstance(item, bool) or not isinstance(item, (str, int, bytes)):
        raise TypeError(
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


def _hashes(data: bytes, seed: int) -> Tuple[int, int]:
    """Two independent 64-bit hashes of ``data`` under ``seed``."""
    digest = hashlib.blake2b(
        seed.to_bytes(8, "little") + data, digest_size=16
    ).digest()
    return (
        int.from_bytes(digest[:8], "little"),
        int.from_bytes(digest[8:], "little"),
    )


def _mix(x: int) -> int:
    """SplitMix64 finaliser: a strong 64-bit integer mixer."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


class MinimalPerfectHash:
    """Bijective hash of a fixed key set onto ``0 .. n-1``.

    Parameters
    ----------
    items:
        The keys.  Duplicates are ignored; at least one key is required
        (a hash onto an empty range is meaningless).
    avg_bucket_size:
        CHD lambda: average keys per bucket, 1..8.  Larger buckets mean
        fewer displacements to store but a harder placement search.
    """

    def __init__(
        self, items: Iterable[Item], avg_bucket_size: int = 3
    ) -> None:
        if isinstance(avg_bucket_size, bool) or not isinstance(
            avg_bucket_size, int
        ):
            raise TypeError("avg_bucket_size must be an int")
        if not 1 <= avg_bucket_size <= 8:
            raise ValueError(
                f"avg_bucket_size must be in [1, 8], got {avg_bucket_size}"
            )
        if isinstance(items, (str, bytes)):
            raise TypeError("items must be an iterable of items, not a string")
        unique = list(dict.fromkeys(_encode(it) for it in items))
        if not unique:
            raise ValueError("items must contain at least one key")
        self._n = len(unique)
        self._avg_bucket_size = avg_bucket_size
        self._num_buckets = max(1, math.ceil(self._n / avg_bucket_size))
        self._seed = 0
        self._displacements: List[int] = [0] * self._num_buckets
        self._build(unique)

    # -- construction ------------------------------------------------------

    def _bucket_and_hash(self, data: bytes, seed: int) -> Tuple[int, int]:
        h_bucket, h_value = _hashes(data, seed)
        return h_bucket % self._num_buckets, h_value

    @staticmethod
    def _position(h_value: int, displacement: int, n: int) -> int:
        mixed = _mix(
            h_value ^ ((displacement * _DISPLACEMENT_MULTIPLIER) & _MASK64)
        )
        return mixed % n

    def _try_build(
        self, encoded: List[bytes], seed: int
    ) -> Optional[List[int]]:
        buckets: List[List[int]] = [[] for _ in range(self._num_buckets)]
        for data in encoded:
            bucket, h_value = self._bucket_and_hash(data, seed)
            buckets[bucket].append(h_value)
        # Largest buckets first: they are hardest to place.
        order = sorted(
            range(self._num_buckets), key=lambda b: -len(buckets[b])
        )
        used = bytearray(self._n)
        displacements = [0] * self._num_buckets
        for bucket in order:
            members = buckets[bucket]
            if not members:
                continue
            displacement = 0
            while True:
                positions = [
                    self._position(h, displacement, self._n) for h in members
                ]
                if len(set(positions)) == len(positions) and all(
                    not used[p] for p in positions
                ):
                    for p in positions:
                        used[p] = 1
                    displacements[bucket] = displacement
                    break
                displacement += 1
                if displacement > _MAX_DISPLACEMENT:
                    return None
        return displacements

    def _build(self, encoded: List[bytes]) -> None:
        for seed in range(_MAX_SEEDS):
            displacements = self._try_build(encoded, seed)
            if displacements is not None:
                self._seed = seed
                self._displacements = displacements
                return
        raise RuntimeError(
            "could not build a minimal perfect hash; "
            "try a smaller avg_bucket_size"
        )

    # -- lookup ------------------------------------------------------------

    def hash(self, item: Item) -> int:
        """Position of ``item`` in ``0 .. n-1``.

        Exact (and collision-free) for keys in the construction set;
        an arbitrary in-range value for other keys.
        """
        bucket, h_value = self._bucket_and_hash(_encode(item), self._seed)
        return self._position(
            h_value, self._displacements[bucket], self._n
        )

    __call__ = hash

    def verify(self, items: Sequence[Item]) -> bool:
        """True iff ``items`` hash bijectively onto ``0 .. n-1``."""
        if len(items) != self._n:
            return False
        return sorted(self.hash(it) for it in items) == list(range(self._n))

    def __len__(self) -> int:
        """Number of keys (also the size of the hash range)."""
        return self._n

    @property
    def num_buckets(self) -> int:
        return self._num_buckets

    @property
    def displacements(self) -> Tuple[int, ...]:
        """The stored per-bucket displacements."""
        return tuple(self._displacements)

    @property
    def max_displacement(self) -> int:
        return max(self._displacements, default=0)

    @property
    def bits_per_item(self) -> float:
        """Approximate stored bits per key.

        Counts each displacement at the bit-width of the largest one
        (a simple fixed-width encoding; CHD's real encoding is tighter).
        """
        width = max(1, self.max_displacement.bit_length())
        return self._num_buckets * width / self._n

    def __repr__(self) -> str:
        return (
            f"MinimalPerfectHash(n={self._n}, "
            f"buckets={self._num_buckets}, "
            f"max_displacement={self.max_displacement}, "
            f"bits_per_item~{self.bits_per_item:.2f})"
        )
