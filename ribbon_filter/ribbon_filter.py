"""Ribbon filter: static approximate set via a banded linear system.

A ribbon filter (Dillinger & Walzer, 2021) stores a fingerprint array
``Z`` of ``m`` slots (``m`` only slightly larger than the number of keys)
such that every key satisfies a *homogeneous* linear equation over GF(2):

    XOR of Z[s + j] for each set bit j of c(key)  ==  fingerprint(key)

where ``s`` is a hash-chosen starting slot and ``c(key)`` is a random
``width``-bit coefficient vector (its first and last bits are forced to 1,
so the equation really spans the ribbon).  Because each equation only
touches a short window ``[s, s + width)``, the system is *banded*.

Construction solves the system by Gaussian elimination over GF(2), where
each variable is a ``fingerprint_bits``-wide value and coefficients are
single bits.  Equations are inserted one at a time: an equation is
reduced by the existing pivot rows (pivot = lowest set coefficient bit);
if it reduces to ``0 == nonzero`` the system is inconsistent and
construction retries with a new seed (and, if needed, a larger ``m``).
Otherwise it becomes a new pivot row.  A final back-substitution pass
assigns ``Z`` (free variables are 0), guaranteeing every key's equation
holds: no false negatives, false-positive rate about
``2**-fingerprint_bits``, at roughly ``(1 + overhead) * fingerprint_bits``
bits per key -- closer to optimal than Bloom/XOR filters.

The filter is static.  Items may be ``str``, ``int`` or ``bytes``.
Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Iterable, List, Optional, Tuple, Union

Item = Union[str, int, bytes]

_MAX_SEEDS_PER_SIZE = 40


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


def _hashes(data: bytes, seed: int) -> Tuple[int, int, int, int]:
    """Four independent 64-bit hashes of ``data`` under ``seed``."""
    digest = hashlib.blake2b(
        seed.to_bytes(8, "little") + data, digest_size=32
    ).digest()
    return tuple(  # type: ignore[return-value]
        int.from_bytes(digest[i * 8:(i + 1) * 8], "little") for i in range(4)
    )


class RibbonFilter:
    """Static approximate set membership with no false negatives.

    Parameters
    ----------
    items:
        The keys to store.  Duplicates are ignored.
    fingerprint_bits:
        Bits per fingerprint, 4..32.  False-positive rate is about
        ``2**-fingerprint_bits``.
    width:
        Ribbon width ``w`` in slots, 8..64.  Wider ribbons solve more
        easily at a given overhead but cost more query work.
    overhead:
        Fractional extra slots beyond one per key, in (0, 1].  Smaller
        overhead means fewer bits per key but more construction retries.
    """

    def __init__(
        self,
        items: Iterable[Item],
        fingerprint_bits: int = 8,
        width: int = 64,
        overhead: float = 0.10,
    ) -> None:
        if isinstance(fingerprint_bits, bool) or not isinstance(
            fingerprint_bits, int
        ):
            raise TypeError("fingerprint_bits must be an int")
        if not 4 <= fingerprint_bits <= 32:
            raise ValueError(
                f"fingerprint_bits must be in [4, 32], got {fingerprint_bits}"
            )
        if isinstance(width, bool) or not isinstance(width, int):
            raise TypeError("width must be an int")
        if not 8 <= width <= 64:
            raise ValueError(f"width must be in [8, 64], got {width}")
        if isinstance(overhead, bool) or not isinstance(
            overhead, (int, float)
        ):
            raise TypeError("overhead must be a number")
        if not 0.0 < overhead <= 1.0:
            raise ValueError(f"overhead must be in (0, 1], got {overhead}")
        if isinstance(items, (str, bytes)):
            raise TypeError("items must be an iterable of items, not a string")
        try:
            unique = list(dict.fromkeys(_encode(it) for it in items))
        except TypeError:
            raise
        self._fingerprint_bits = fingerprint_bits
        self._mask = (1 << fingerprint_bits) - 1
        self._width = width
        self._overhead = float(overhead)
        self._n = len(unique)
        self._seed = 0
        self._array: List[int] = []
        if self._n:
            self._build(unique)

    # -- construction ----------------------------------------------------

    def _equation(
        self, data: bytes, seed: int, m: int
    ) -> Tuple[int, int]:
        """Coefficient bitmask over ``m`` variables, and the fingerprint."""
        h0, h1, h2, h3 = _hashes(data, seed)
        width = self._width
        start = h0 % (m - width + 1)
        # Random width-bit coefficients; force both ends to 1.
        coeff = (h1 ^ (h2 << 1)) & ((1 << width) - 1)
        coeff |= 1 | (1 << (width - 1))
        return coeff << start, h3 & self._mask

    def _try_build(
        self, encoded: List[bytes], seed: int, m: int
    ) -> Optional[List[int]]:
        """Gaussian elimination; returns ``Z`` or ``None`` if inconsistent."""
        # pivot column -> (coefficient mask, right-hand side)
        rows: Dict[int, Tuple[int, int]] = {}
        for data in encoded:
            mask, rhs = self._equation(data, seed, m)
            while mask:
                pivot = (mask & -mask).bit_length() - 1
                row = rows.get(pivot)
                if row is None:
                    rows[pivot] = (mask, rhs)
                    break
                mask ^= row[0]
                rhs ^= row[1]
            else:
                if rhs != 0:
                    return None  # 0 == nonzero: inconsistent system
                # Redundant equation (0 == 0): fine, it already holds.

        # Back substitution, highest pivot first.  In each row the pivot
        # is the lowest set bit, so every other variable is higher and
        # already assigned when going descending.  Free variables stay 0.
        array = [0] * m
        for pivot in sorted(rows, reverse=True):
            mask, rhs = rows[pivot]
            value = rhs
            rest = mask & ~(1 << pivot)
            while rest:
                low = rest & -rest
                value ^= array[low.bit_length() - 1]
                rest ^= low
            array[pivot] = value
        return array

    def _build(self, encoded: List[bytes]) -> None:
        m = max(
            self._width,
            math.ceil(self._n * (1.0 + self._overhead)),
        )
        seed = 0
        while True:
            for _ in range(_MAX_SEEDS_PER_SIZE):
                array = self._try_build(encoded, seed, m)
                if array is not None:
                    self._array = array
                    self._seed = seed
                    return
                seed += 1
            m = int(m * 1.05) + 1  # grow slightly and keep trying

    # -- queries ----------------------------------------------------------

    def __contains__(self, item: Item) -> bool:
        data = _encode(item)
        if self._n == 0:
            return False
        mask, fingerprint = self._equation(data, self._seed, len(self._array))
        value = 0
        while mask:
            low = mask & -mask
            value ^= self._array[low.bit_length() - 1]
            mask ^= low
        return value == fingerprint

    def contains(self, item: Item) -> bool:
        """Return True if ``item`` is (probably) in the set."""
        return item in self

    def __len__(self) -> int:
        """Number of distinct keys stored."""
        return self._n

    @property
    def fingerprint_bits(self) -> int:
        return self._fingerprint_bits

    @property
    def width(self) -> int:
        return self._width

    @property
    def size(self) -> int:
        """Number of fingerprint slots (``m``)."""
        return len(self._array)

    @property
    def bits_per_item(self) -> float:
        """Fingerprint-array bits per stored key (0.0 for an empty set)."""
        if self._n == 0:
            return 0.0
        return len(self._array) * self._fingerprint_bits / self._n

    @property
    def expected_false_positive_rate(self) -> float:
        return 2.0 ** -self._fingerprint_bits

    def __repr__(self) -> str:
        return (
            f"RibbonFilter(n={self._n}, "
            f"fingerprint_bits={self._fingerprint_bits}, "
            f"width={self._width}, slots={len(self._array)}, "
            f"bits_per_item={self.bits_per_item:.2f})"
        )
