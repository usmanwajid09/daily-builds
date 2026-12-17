"""Blocked Bloom filter: a Bloom filter laid out in cache-line blocks.

A plain Bloom filter scatters its ``k`` hash positions across the whole
bit array, so every lookup touches ``k`` random cache lines.  A blocked
Bloom filter first hashes the item to one block (sized to a cache line,
512 bits = 64 bytes by default) and then sets/tests all ``k`` bits inside
that block.  Each operation therefore touches a single cache line, at
the cost of a slightly higher false-positive rate than a plain Bloom
filter with the same number of bits (blocks fill unevenly).

As with any Bloom filter there are no false negatives, false positives
are possible, and deletion is not supported (clearing a bit could clear
another item's bit).  Use :meth:`BlockedBloomFilter.from_capacity` to
size a filter for an expected item count and target error rate.

Items may be ``str``, ``int`` or ``bytes``.  Only the standard library
is used.
"""

from __future__ import annotations

import hashlib
import math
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


class BlockedBloomFilter:
    """Approximate set: insert / contains, no deletion.

    Parameters
    ----------
    num_blocks:
        Number of blocks.  Total size is ``num_blocks * bits_per_block``
        bits.
    bits_per_block:
        Bits per block; 512 bits is one 64-byte cache line.
    num_hashes:
        Bit positions set/tested per item, all inside its block.
    seed:
        Hash seed, for deterministic behaviour.
    """

    def __init__(
        self,
        num_blocks: int = 256,
        bits_per_block: int = 512,
        num_hashes: int = 7,
        seed: int = 0,
    ) -> None:
        if not isinstance(num_blocks, int) or isinstance(num_blocks, bool) or num_blocks < 1:
            raise ValueError(f"num_blocks must be a positive integer, got {num_blocks!r}")
        if (
            not isinstance(bits_per_block, int)
            or isinstance(bits_per_block, bool)
            or bits_per_block < 8
        ):
            raise ValueError(
                f"bits_per_block must be an integer >= 8, got {bits_per_block!r}"
            )
        if not isinstance(num_hashes, int) or not 1 <= num_hashes <= 32:
            raise ValueError(
                f"num_hashes must be an integer in [1, 32], got {num_hashes!r}"
            )
        if num_hashes > bits_per_block:
            raise ValueError(
                f"num_hashes ({num_hashes}) must not exceed "
                f"bits_per_block ({bits_per_block})"
            )
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

        self.num_blocks = num_blocks
        self.bits_per_block = bits_per_block
        self.num_hashes = num_hashes
        self.seed = seed
        # One Python int per block used as a bitmask.
        self._blocks: List[int] = [0] * num_blocks
        self._count = 0

    @classmethod
    def from_capacity(
        cls,
        capacity: int,
        false_positive_rate: float = 0.01,
        bits_per_block: int = 512,
        seed: int = 0,
    ) -> "BlockedBloomFilter":
        """Size a filter for ``capacity`` items at a target error rate.

        Uses the standard Bloom sizing formulas (bits per item
        ``-ln(p) / ln(2)**2``, optimal hashes ``bits_per_item * ln 2``),
        rounded up to whole blocks.  The achieved rate is slightly worse
        than the target because blocks fill unevenly.
        """
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        if (
            not isinstance(false_positive_rate, (int, float))
            or isinstance(false_positive_rate, bool)
            or not 0.0 < float(false_positive_rate) < 1.0
        ):
            raise ValueError(
                "false_positive_rate must be a number in (0, 1), "
                f"got {false_positive_rate!r}"
            )
        if not isinstance(bits_per_block, int) or bits_per_block < 8:
            raise ValueError(
                f"bits_per_block must be an integer >= 8, got {bits_per_block!r}"
            )
        bits_per_item = -math.log(false_positive_rate) / (math.log(2) ** 2)
        total_bits = math.ceil(capacity * bits_per_item)
        num_blocks = max(1, math.ceil(total_bits / bits_per_block))
        num_hashes = max(1, min(32, round(bits_per_item * math.log(2))))
        return cls(
            num_blocks=num_blocks,
            bits_per_block=bits_per_block,
            num_hashes=num_hashes,
            seed=seed,
        )

    # -- hashing -----------------------------------------------------

    def _block_and_positions(self, item: Item) -> Tuple[int, List[int]]:
        """The item's block index and its bit positions inside the block."""
        digest = hashlib.blake2b(
            self.seed.to_bytes(8, "little") + _encode(item), digest_size=24
        ).digest()
        h_block = int.from_bytes(digest[0:8], "little")
        h1 = int.from_bytes(digest[8:16], "little")
        # Odd step guarantees the double-hashing walk cycles well.
        step = int.from_bytes(digest[16:24], "little") | 1
        block = h_block % self.num_blocks
        positions = [
            (h1 + i * step) % self.bits_per_block for i in range(self.num_hashes)
        ]
        return block, positions

    # -- core operations ---------------------------------------------

    def insert(self, item: Item) -> bool:
        """Insert ``item`` (sets its ``num_hashes`` bits in one block)."""
        block, positions = self._block_and_positions(item)
        mask = 0
        for pos in positions:
            mask |= 1 << pos
        self._blocks[block] |= mask
        self._count += 1
        return True

    def contains(self, item: Item) -> bool:
        """True if ``item`` is probably present; False means definitely not."""
        block, positions = self._block_and_positions(item)
        bits = self._blocks[block]
        return all(bits & (1 << pos) for pos in positions)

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
        self._blocks = [0] * self.num_blocks
        self._count = 0

    # -- reporting ---------------------------------------------------

    @property
    def total_bits(self) -> int:
        return self.num_blocks * self.bits_per_block

    def bits_set(self) -> int:
        """How many bits are currently set across all blocks."""
        return sum(bin(block).count("1") for block in self._blocks)

    def fill_ratio(self) -> float:
        """Fraction of all bits set, in [0, 1]."""
        return self.bits_set() / self.total_bits

    def false_positive_estimate(self) -> float:
        """Estimated false-positive probability, from the actual fill.

        A non-member is a false positive when all ``num_hashes`` of its
        bits happen to be set, approximated as ``fill_ratio**num_hashes``.
        """
        return self.fill_ratio() ** self.num_hashes

    def __contains__(self, item: Item) -> bool:
        return self.contains(item)

    def __len__(self) -> int:
        """Number of insert calls (duplicates included)."""
        return self._count

    def __repr__(self) -> str:
        return (
            f"BlockedBloomFilter(num_blocks={self.num_blocks}, "
            f"bits_per_block={self.bits_per_block}, "
            f"num_hashes={self.num_hashes}, len={self._count}, "
            f"fill_ratio={self.fill_ratio():.3f})"
        )
