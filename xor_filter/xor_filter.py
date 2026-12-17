"""XOR filter: a compact static approximate set (Graf & Lemire, 2020).

An XOR filter is built once from a fixed set of keys and then answers
membership queries with no false negatives and a false-positive rate of
about ``2**-fingerprint_bits``, using roughly ``1.23 * fingerprint_bits``
bits per key -- less than a Bloom filter at the same error rate.

Construction assigns each key three slots in a fingerprint array ``B``
(one in each of three equal segments) such that

    B[h0] XOR B[h1] XOR B[h2] == fingerprint(key)

This is solved by *peeling*: repeatedly find a slot that only one
remaining key maps to, remove that key (remembering the order), and
continue.  If peeling gets stuck, construction retries with a different
hash seed.  Once every key is peeled, the array is filled in reverse
peeling order, which guarantees each key's equation holds.

The filter is static: there is no insert or delete after construction.
Rebuild it when the set changes.

Items may be ``str``, ``int`` or ``bytes``.  Only the standard library
is used.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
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


def _hashes(data: bytes, seed: int) -> Tuple[int, int, int, int]:
    """Four independent 64-bit hashes of ``data`` under ``seed``."""
    digest = hashlib.blake2b(
        seed.to_bytes(8, "little") + data, digest_size=32
    ).digest()
    return tuple(
        int.from_bytes(digest[i * 8:(i + 1) * 8], "little") for i in range(4)
    )  # type: ignore[return-value]


class XorFilter:
    """Static approximate set built from a fixed collection of items.

    Parameters
    ----------
    items:
        The keys to store.  Duplicates are ignored.  May be empty.
    fingerprint_bits:
        Bits per fingerprint; the false-positive rate is about
        ``2**-fingerprint_bits`` (8 bits -> ~0.4%).
    seed:
        First hash seed to try; construction increments it until
        peeling succeeds.
    max_attempts:
        Maximum number of seeds to try before giving up.
    """

    def __init__(
        self,
        items: Iterable[Item] = (),
        fingerprint_bits: int = 8,
        seed: int = 0,
        max_attempts: int = 100,
    ) -> None:
        if isinstance(items, (str, bytes)):
            raise ValueError("items must be an iterable of items, not a single item")
        if not isinstance(fingerprint_bits, int) or not 4 <= fingerprint_bits <= 16:
            raise ValueError(
                "fingerprint_bits must be an integer in [4, 16], "
                f"got {fingerprint_bits!r}"
            )
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        if not isinstance(max_attempts, int) or max_attempts < 1:
            raise ValueError(
                f"max_attempts must be a positive integer, got {max_attempts!r}"
            )

        # Deduplicate while keeping a deterministic order.
        unique: List[bytes] = []
        seen = set()
        for item in items:
            encoded = _encode(item)
            if encoded not in seen:
                seen.add(encoded)
                unique.append(encoded)

        self.fingerprint_bits = fingerprint_bits
        self._count = len(unique)
        # ~1.23 slots per key makes peeling succeed with high probability.
        segment = max(4, math.ceil(1.23 * self._count / 3) + 1)
        self._segment_size = segment
        self._size = 3 * segment
        self._fingerprints: List[int] = [0] * self._size
        self.seed_used: Optional[int] = None
        self.attempts = 0

        if self._count == 0:
            self.seed_used = seed
            self.attempts = 1
            return

        for attempt in range(max_attempts):
            self.attempts = attempt + 1
            if self._try_build(unique, seed + attempt):
                self.seed_used = seed + attempt
                return
        raise RuntimeError(
            f"could not build XOR filter for {self._count} items after "
            f"{max_attempts} seeds; try a larger max_attempts"
        )

    # -- construction ------------------------------------------------

    def _positions_and_fingerprint(
        self, encoded: bytes, seed: int
    ) -> Tuple[Tuple[int, int, int], int]:
        h0, h1, h2, hf = _hashes(encoded, seed)
        seg = self._segment_size
        positions = (h0 % seg, seg + h1 % seg, 2 * seg + h2 % seg)
        mask = (1 << self.fingerprint_bits) - 1
        fp = hf & mask
        return positions, (fp if fp != 0 else 1)

    def _try_build(self, keys: List[bytes], seed: int) -> bool:
        """Attempt peeling construction with ``seed``; True on success."""
        hashes = [self._positions_and_fingerprint(k, seed) for k in keys]
        # slot -> set of key indexes mapping to it
        slot_keys: List[set] = [set() for _ in range(self._size)]
        for idx, (positions, _fp) in enumerate(hashes):
            for pos in positions:
                slot_keys[pos].add(idx)

        queue = deque(
            pos for pos in range(self._size) if len(slot_keys[pos]) == 1
        )
        peeled: List[Tuple[int, int]] = []  # (key index, its singleton slot)
        removed = [False] * len(keys)

        while queue:
            slot = queue.popleft()
            if len(slot_keys[slot]) != 1:
                continue
            key_idx = next(iter(slot_keys[slot]))
            if removed[key_idx]:
                continue
            removed[key_idx] = True
            peeled.append((key_idx, slot))
            for pos in hashes[key_idx][0]:
                slot_keys[pos].discard(key_idx)
                if len(slot_keys[pos]) == 1:
                    queue.append(pos)

        if len(peeled) != len(keys):
            return False  # peeling got stuck; caller retries a new seed

        array = [0] * self._size
        for key_idx, slot in reversed(peeled):
            positions, fp = hashes[key_idx]
            value = fp
            for pos in positions:
                if pos != slot:
                    value ^= array[pos]
            array[slot] = value
        self._fingerprints = array
        return True

    # -- queries -----------------------------------------------------

    def contains(self, item: Item) -> bool:
        """True if ``item`` is probably in the set; False means definitely not."""
        if self._count == 0:
            _encode(item)  # still validate the item
            return False
        positions, fp = self._positions_and_fingerprint(
            _encode(item), self.seed_used  # type: ignore[arg-type]
        )
        return (
            self._fingerprints[positions[0]]
            ^ self._fingerprints[positions[1]]
            ^ self._fingerprints[positions[2]]
        ) == fp

    def false_positive_estimate(self) -> float:
        """Approximate false-positive probability for a non-member."""
        return 2.0 ** -self.fingerprint_bits

    @property
    def size(self) -> int:
        """Number of fingerprint slots in the array."""
        return self._size

    @property
    def fingerprints(self) -> Tuple[int, ...]:
        """The fingerprint array, as an immutable tuple."""
        return tuple(self._fingerprints)

    def bits_per_item(self) -> float:
        """Memory used per stored item, in bits (0 for an empty filter)."""
        if self._count == 0:
            return 0.0
        return self._size * self.fingerprint_bits / self._count

    def __contains__(self, item: Item) -> bool:
        return self.contains(item)

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        return (
            f"XorFilter(len={self._count}, size={self._size}, "
            f"fingerprint_bits={self.fingerprint_bits}, "
            f"seed_used={self.seed_used}, attempts={self.attempts})"
        )
