"""Morton filter: a compressed counting quotient-style filter.

A Morton filter (Breslow & Jayasena, 2018) is a dynamic approximate set
that, unlike Bloom/XOR/ribbon filters, supports insert, delete and
approximate counting.  It is a compressed variant of the counting
quotient filter: the table is split into blocks of slots, each occupied
slot stores a short *fingerprint* of its key plus a small *counter*
(how many times that fingerprint was inserted), instead of the key
itself.  That compression is what buys space, at the cost of the usual
fingerprint false positives.

This is a simplified but correct version.  A key hashes to a *home
block* and a fingerprint.  Its slot may live in its home block or in one
of the next ``window_blocks - 1`` blocks (wrapping around); each slot
also stores its *displacement* (distance from its home block, a few
bits, like quotient-filter metadata) so entries can be relocated safely
without ever leaving the window their queries search:

* ``insert`` increments the counter if the fingerprint is already in
  the window, else uses the first empty slot in the window, else tries
  *block relocation* -- moving a resident entry that still has room to
  move further from its own home block into an empty slot, freeing a
  slot in this window.  If none of that works it returns ``False``
  (table too full / unlucky clustering) rather than corrupting state.
* ``contains`` scans the window for a matching fingerprint whose
  displacement matches the block offset.  No false negatives for keys
  whose insert returned ``True`` and that have not been deleted.
* ``delete`` decrements the counter and frees the slot at zero.
* ``count`` returns the stored counter: exact unless two keys collided
  on (home block, fingerprint), the counter saturated, or a false
  positive matched -- hence *approximate* counting.

Space per slot is ``fingerprint_bits + counter_bits + displacement_bits``
bits.  Items may be ``str``, ``int`` or ``bytes``.  Standard library only.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Optional, Tuple, Union

Item = Union[str, int, bytes]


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


class _Slot:
    __slots__ = ("fingerprint", "counter", "displacement")

    def __init__(self, fingerprint: int, counter: int, displacement: int):
        self.fingerprint = fingerprint
        self.counter = counter
        self.displacement = displacement


class MortonFilter:
    """Dynamic approximate set with insert / delete / approximate count.

    Parameters
    ----------
    capacity:
        Approximate number of slots; rounded up to whole blocks.
    block_size:
        Slots per block (default 8).
    fingerprint_bits:
        Bits per fingerprint, 4..32.  Longer fingerprints mean fewer
        false positives but more bits per slot.
    counter_bits:
        Bits per counter, 1..8.  Counters saturate at
        ``2**counter_bits - 1``.
    window_blocks:
        How many consecutive blocks (from the home block) an entry may
        occupy.  Must not exceed the number of blocks.
    """

    def __init__(
        self,
        capacity: int = 1024,
        block_size: int = 8,
        fingerprint_bits: int = 12,
        counter_bits: int = 4,
        window_blocks: int = 8,
    ) -> None:
        for name, value in (
            ("capacity", capacity),
            ("block_size", block_size),
            ("fingerprint_bits", fingerprint_bits),
            ("counter_bits", counter_bits),
            ("window_blocks", window_blocks),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if not 4 <= fingerprint_bits <= 32:
            raise ValueError(
                f"fingerprint_bits must be in [4, 32], got {fingerprint_bits}"
            )
        if not 1 <= counter_bits <= 8:
            raise ValueError(
                f"counter_bits must be in [1, 8], got {counter_bits}"
            )
        if window_blocks < 1:
            raise ValueError(
                f"window_blocks must be >= 1, got {window_blocks}"
            )
        self._block_size = block_size
        self._num_blocks = max(1, math.ceil(capacity / block_size))
        if window_blocks > self._num_blocks:
            raise ValueError(
                f"window_blocks ({window_blocks}) exceeds number of "
                f"blocks ({self._num_blocks}); increase capacity"
            )
        self._fingerprint_bits = fingerprint_bits
        self._counter_bits = counter_bits
        self._window_blocks = window_blocks
        self._max_counter = (1 << counter_bits) - 1
        self._blocks: List[List[Optional[_Slot]]] = [
            [None] * block_size for _ in range(self._num_blocks)
        ]
        self._occupied = 0        # slots in use
        self._total_inserted = 0  # sum of counters (capped per slot)

    # -- hashing -----------------------------------------------------------

    def _home_and_fingerprint(self, item: Item) -> Tuple[int, int]:
        data = _encode(item)
        digest = hashlib.blake2b(data, digest_size=16).digest()
        h0 = int.from_bytes(digest[:8], "little")
        h1 = int.from_bytes(digest[8:], "little")
        home = h0 % self._num_blocks
        fingerprint = h1 & ((1 << self._fingerprint_bits) - 1)
        return home, fingerprint

    def _find(self, home: int, fingerprint: int) -> Optional[Tuple[int, int]]:
        """Locate (block, index) of a matching slot in the window."""
        for offset in range(self._window_blocks):
            block = (home + offset) % self._num_blocks
            for index, slot in enumerate(self._blocks[block]):
                if (
                    slot is not None
                    and slot.fingerprint == fingerprint
                    and slot.displacement == offset
                ):
                    return block, index
        return None

    def _first_empty(self, home: int) -> Optional[Tuple[int, int, int]]:
        """First empty (block, index, offset) in the window, if any."""
        for offset in range(self._window_blocks):
            block = (home + offset) % self._num_blocks
            for index, slot in enumerate(self._blocks[block]):
                if slot is None:
                    return block, index, offset
        return None

    def _relocate_one(self, home: int) -> bool:
        """Move one resident of this window further from its own home.

        Frees a slot inside ``home``'s window if some resident entry can
        move to an empty slot that is still inside *its* window (its
        stored displacement says how far it has already travelled).
        """
        for offset in range(self._window_blocks):
            block = (home + offset) % self._num_blocks
            for index, slot in enumerate(self._blocks[block]):
                if slot is None or slot.displacement >= self._window_blocks - 1:
                    continue
                own_home = (block - slot.displacement) % self._num_blocks
                # Blocks this entry may still move to, beyond its current
                # block, staying inside its own window.
                for new_disp in range(
                    slot.displacement + 1, self._window_blocks
                ):
                    target = (own_home + new_disp) % self._num_blocks
                    if target == block:
                        continue
                    for t_index, t_slot in enumerate(self._blocks[target]):
                        if t_slot is None:
                            slot.displacement = new_disp
                            self._blocks[target][t_index] = slot
                            self._blocks[block][index] = None
                            return True
        return False

    # -- operations --------------------------------------------------------

    def insert(self, item: Item) -> bool:
        """Insert ``item``; return False if no slot could be found."""
        home, fingerprint = self._home_and_fingerprint(item)
        found = self._find(home, fingerprint)
        if found is not None:
            slot = self._blocks[found[0]][found[1]]
            assert slot is not None
            if slot.counter < self._max_counter:
                slot.counter += 1
                self._total_inserted += 1
            return True
        empty = self._first_empty(home)
        if empty is None and self._relocate_one(home):
            empty = self._first_empty(home)
        if empty is None:
            return False
        block, index, offset = empty
        self._blocks[block][index] = _Slot(fingerprint, 1, offset)
        self._occupied += 1
        self._total_inserted += 1
        return True

    def __contains__(self, item: Item) -> bool:
        home, fingerprint = self._home_and_fingerprint(item)
        return self._find(home, fingerprint) is not None

    def contains(self, item: Item) -> bool:
        """Return True if ``item`` is (probably) present."""
        return item in self

    def count(self, item: Item) -> int:
        """Approximate number of times ``item`` was inserted (0 if absent)."""
        home, fingerprint = self._home_and_fingerprint(item)
        found = self._find(home, fingerprint)
        if found is None:
            return 0
        slot = self._blocks[found[0]][found[1]]
        assert slot is not None
        return slot.counter

    def delete(self, item: Item) -> bool:
        """Remove one occurrence; return False if not (probably) present."""
        home, fingerprint = self._home_and_fingerprint(item)
        found = self._find(home, fingerprint)
        if found is None:
            return False
        block, index = found
        slot = self._blocks[block][index]
        assert slot is not None
        slot.counter -= 1
        self._total_inserted -= 1
        if slot.counter == 0:
            self._blocks[block][index] = None
            self._occupied -= 1
        return True

    # -- introspection -----------------------------------------------------

    @property
    def capacity(self) -> int:
        """Total slots (blocks * block_size)."""
        return self._num_blocks * self._block_size

    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    @property
    def occupied_slots(self) -> int:
        return self._occupied

    @property
    def load_factor(self) -> float:
        return self._occupied / self.capacity

    def __len__(self) -> int:
        """Sum of counters: total insertions not yet deleted (approx.)."""
        return self._total_inserted

    @property
    def displacement_bits(self) -> int:
        return max(1, math.ceil(math.log2(self._window_blocks)))

    @property
    def bits_per_slot(self) -> int:
        return (
            self._fingerprint_bits
            + self._counter_bits
            + self.displacement_bits
        )

    def __repr__(self) -> str:
        return (
            f"MortonFilter(capacity={self.capacity}, "
            f"occupied={self._occupied}, load={self.load_factor:.2f}, "
            f"bits_per_slot={self.bits_per_slot})"
        )
