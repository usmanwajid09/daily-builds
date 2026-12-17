"""Quotient filter: approximate set membership with deletion support.

Each item is hashed to ``quotient_bits + remainder_bits`` bits and split
in two: the high bits are the *quotient*, which selects the item's home
slot in a table of ``2**quotient_bits`` slots, and the low bits are the
*remainder*, which is what gets stored.  Lookup probes forward from the
home slot (linear probing) comparing remainders, so an item is found
only if a stored remainder matches -- a non-member matches with
probability roughly ``load_factor / 2**remainder_bits``.

This is a simplified, educational variant of the Bender et al. quotient
filter: the canonical design encodes each entry's quotient implicitly in
its position within a *run* of remainders (using occupied / continuation
/ shifted metadata bits), which saves the quotient bits.  Here the
quotient is kept in an explicit metadata array next to the remainders.
That costs a few extra bits per entry but makes deletion straightforward
and exact: deleting uses backward-shift deletion, so probe chains stay
intact and no false negatives are introduced.  Like the canonical
filter, it supports insert, contains and delete, and nearby quotients
share cache lines because probing is local.

Items may be ``str``, ``int`` or ``bytes``.  Only the standard library
is used.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, List, Optional, Tuple, Union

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


class QuotientFilter:
    """Approximate set with insert / contains / delete.

    Parameters
    ----------
    quotient_bits:
        Bits of quotient; the table has ``2**quotient_bits`` slots.
    remainder_bits:
        Bits of remainder stored per entry.  More bits means fewer
        false positives (roughly ``load_factor / 2**remainder_bits``).
    max_load_factor:
        Inserts are refused (``RuntimeError``) once the table would
        exceed this fraction full, keeping probe lengths short.
    seed:
        Hash seed, for deterministic behaviour.
    """

    def __init__(
        self,
        quotient_bits: int = 12,
        remainder_bits: int = 8,
        max_load_factor: float = 0.9,
        seed: int = 0,
    ) -> None:
        if not isinstance(quotient_bits, int) or not 4 <= quotient_bits <= 24:
            raise ValueError(
                f"quotient_bits must be an integer in [4, 24], got {quotient_bits!r}"
            )
        if not isinstance(remainder_bits, int) or not 4 <= remainder_bits <= 24:
            raise ValueError(
                f"remainder_bits must be an integer in [4, 24], got {remainder_bits!r}"
            )
        if not isinstance(max_load_factor, (int, float)) or isinstance(
            max_load_factor, bool
        ) or not 0.1 <= float(max_load_factor) <= 0.95:
            raise ValueError(
                "max_load_factor must be a number in [0.1, 0.95], "
                f"got {max_load_factor!r}"
            )
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

        self.quotient_bits = quotient_bits
        self.remainder_bits = remainder_bits
        self.max_load_factor = float(max_load_factor)
        self.seed = seed
        self.capacity = 1 << quotient_bits
        # Parallel arrays: remainder stored in the slot, and the quotient
        # of the entry occupying it (None = empty slot).
        self._remainders: List[Optional[int]] = [None] * self.capacity
        self._quotients: List[Optional[int]] = [None] * self.capacity
        self._count = 0

    # -- hashing -----------------------------------------------------

    def _split(self, item: Item) -> Tuple[int, int]:
        """Split ``item``'s hash into (quotient, remainder)."""
        digest = hashlib.blake2b(
            self.seed.to_bytes(8, "little") + _encode(item), digest_size=8
        ).digest()
        value = int.from_bytes(digest, "little")
        remainder = value & ((1 << self.remainder_bits) - 1)
        quotient = (value >> self.remainder_bits) & (self.capacity - 1)
        return quotient, remainder

    # -- core operations ---------------------------------------------

    def insert(self, item: Item) -> bool:
        """Insert ``item``; raises RuntimeError if the table is too full."""
        if (self._count + 1) / self.capacity > self.max_load_factor:
            raise RuntimeError(
                f"quotient filter is full: {self._count}/{self.capacity} slots "
                f"used (max load factor {self.max_load_factor}); "
                "rebuild with more quotient_bits"
            )
        quotient, remainder = self._split(item)
        slot = quotient
        while self._remainders[slot] is not None:
            slot = (slot + 1) % self.capacity
        self._remainders[slot] = remainder
        self._quotients[slot] = quotient
        self._count += 1
        return True

    def contains(self, item: Item) -> bool:
        """True if ``item`` is probably present; False means definitely not."""
        quotient, remainder = self._split(item)
        slot = quotient
        for _ in range(self.capacity):
            if self._remainders[slot] is None:
                return False
            if (
                self._quotients[slot] == quotient
                and self._remainders[slot] == remainder
            ):
                return True
            slot = (slot + 1) % self.capacity
        return False

    def delete(self, item: Item) -> bool:
        """Remove one copy of ``item``; True if an entry was removed.

        Uses backward-shift deletion: after clearing the slot, entries
        further along the probe chain are shifted back into the hole
        whenever their home slot is not inside the shifted interval, so
        later lookups still find them.
        """
        quotient, remainder = self._split(item)
        slot = quotient
        for _ in range(self.capacity):
            if self._remainders[slot] is None:
                return False
            if (
                self._quotients[slot] == quotient
                and self._remainders[slot] == remainder
            ):
                break
            slot = (slot + 1) % self.capacity
        else:
            return False

        hole = slot
        self._remainders[hole] = None
        self._quotients[hole] = None
        self._count -= 1

        # Backward shift: scan the rest of the cluster.
        slot = (hole + 1) % self.capacity
        while self._remainders[slot] is not None:
            home = self._quotients[slot]
            assert home is not None
            # The entry may move into the hole unless its home slot lies
            # in the cyclic interval (hole, slot] -- then a lookup
            # starting at its home would stop at the new empty slot.
            if not self._in_cyclic_interval(home, hole, slot):
                self._remainders[hole] = self._remainders[slot]
                self._quotients[hole] = self._quotients[slot]
                self._remainders[slot] = None
                self._quotients[slot] = None
                hole = slot
            slot = (slot + 1) % self.capacity
        return True

    @staticmethod
    def _in_cyclic_interval(value: int, start_exclusive: int, end_inclusive: int) -> bool:
        if start_exclusive < end_inclusive:
            return start_exclusive < value <= end_inclusive
        return value > start_exclusive or value <= end_inclusive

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
        self._remainders = [None] * self.capacity
        self._quotients = [None] * self.capacity
        self._count = 0

    # -- reporting ---------------------------------------------------

    def load_factor(self) -> float:
        """Fraction of slots occupied, in [0, 1]."""
        return self._count / self.capacity

    def false_positive_estimate(self) -> float:
        """Approximate false-positive probability for a non-member."""
        return min(1.0, self.load_factor() / (1 << self.remainder_bits))

    def __contains__(self, item: Item) -> bool:
        return self.contains(item)

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        return (
            f"QuotientFilter(quotient_bits={self.quotient_bits}, "
            f"remainder_bits={self.remainder_bits}, len={self._count}, "
            f"load_factor={self.load_factor():.3f})"
        )
