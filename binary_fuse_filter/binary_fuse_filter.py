"""Binary Fuse filter: a compact static approximate set (Graf & Lemire, 2022).

A binary fuse filter improves on the XOR filter's space usage by giving
each key three slots in three *consecutive segments* of a fingerprint
array ``B`` (rather than three widely separated segments).  The locality
makes peeling succeed at a lower array-to-key ratio, so the filter uses
fewer bits per key at the same false-positive rate ``2**-fingerprint_bits``.

Construction: for a key, a hash chooses a starting segment ``s`` and an
offset ``o`` inside it; the three slots are

    s*seg + o,  (s+1)*seg + (o XOR a),  (s+2)*seg + (o XOR b)

where ``a`` and ``b`` come from further hash bits.  We need

    B[p0] XOR B[p1] XOR B[p2] == fingerprint(key)

for every key.  This is solved by *peeling*: repeatedly find a slot that
only one remaining key maps to, remove that key (remembering the order
and the slot), and continue.  If peeling gets stuck, construction retries
with a new hash seed, and if many seeds fail it adds one more segment
(slightly more space) and keeps trying.  Once every key is peeled, the
array is filled in reverse peeling order, which guarantees each key's
equation holds, hence there are no false negatives.

The filter is static: no insert or delete after construction; rebuild it
when the set changes.  Items may be ``str``, ``int`` or ``bytes``.
Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from typing import Iterable, List, Optional, Tuple, Union

Item = Union[str, int, bytes]

_MAX_SEEDS_PER_SIZE = 60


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


def _hashes(data: bytes, seed: int) -> Tuple[int, int, int, int, int]:
    """Five independent 64-bit hashes of ``data`` under ``seed``."""
    digest = hashlib.blake2b(
        seed.to_bytes(8, "little") + data, digest_size=40
    ).digest()
    return tuple(  # type: ignore[return-value]
        int.from_bytes(digest[i * 8:(i + 1) * 8], "little") for i in range(5)
    )


def _segment_length(n: int) -> int:
    """Power-of-two segment length, growing slowly with the set size.

    Larger segments peel more easily but round the array size up more;
    roughly ``n / 16`` (clamped to [16, 512]) is a good trade-off here.
    """
    target = max(16, min(512, n // 16))
    return 1 << max(4, round(math.log2(target)))


class BinaryFuseFilter:
    """Static approximate set membership with no false negatives.

    Parameters
    ----------
    items:
        The keys to store.  Duplicates are ignored.
    fingerprint_bits:
        Bits per fingerprint, 4..32.  The false-positive rate is about
        ``2**-fingerprint_bits``.
    """

    def __init__(
        self, items: Iterable[Item], fingerprint_bits: int = 8
    ) -> None:
        if isinstance(fingerprint_bits, bool) or not isinstance(
            fingerprint_bits, int
        ):
            raise TypeError("fingerprint_bits must be an int")
        if not 4 <= fingerprint_bits <= 32:
            raise ValueError(
                f"fingerprint_bits must be in [4, 32], got {fingerprint_bits}"
            )
        if isinstance(items, (str, bytes)):
            raise TypeError("items must be an iterable of items, not a string")
        # A non-iterable ``items`` raises TypeError here, as do bad items.
        unique = list(dict.fromkeys(_encode(it) for it in items))

        self._fingerprint_bits = fingerprint_bits
        self._mask = (1 << fingerprint_bits) - 1
        self._n = len(unique)
        self._segment_length = _segment_length(max(self._n, 1))
        self._seed = 0
        self._array: List[int] = []
        self._num_segments = 0
        if self._n:
            self._build(unique)

    # -- construction ----------------------------------------------------

    def _positions(
        self, data: bytes, seed: int, num_segments: int
    ) -> Tuple[Tuple[int, int, int], int]:
        seg = self._segment_length
        h = _hashes(data, seed)
        start = h[0] % (num_segments - 2)
        offset = h[1] % seg
        positions = (
            start * seg + offset,
            (start + 1) * seg + (offset ^ (h[2] % seg)),
            (start + 2) * seg + (offset ^ (h[3] % seg)),
        )
        fingerprint = h[4] & self._mask
        return positions, fingerprint

    def _try_build(
        self, encoded: List[bytes], seed: int, num_segments: int
    ) -> Optional[List[int]]:
        """One peeling attempt; returns the filled array or ``None``."""
        m = num_segments * self._segment_length
        slots: List[Tuple[int, int, int]] = []
        fingerprints: List[int] = []
        for data in encoded:
            pos, fp = self._positions(data, seed, num_segments)
            slots.append(pos)
            fingerprints.append(fp)

        count = [0] * m
        xor_index = [0] * m
        for idx, pos in enumerate(slots):
            for p in pos:
                count[p] += 1
                xor_index[p] ^= idx

        queue = deque(p for p in range(m) if count[p] == 1)
        removed = [False] * len(encoded)
        peel_order: List[Tuple[int, int]] = []  # (key index, lone slot)
        while queue:
            p = queue.popleft()
            if count[p] != 1:
                continue
            idx = xor_index[p]
            if removed[idx]:
                continue
            removed[idx] = True
            peel_order.append((idx, p))
            for q in slots[idx]:
                count[q] -= 1
                xor_index[q] ^= idx
                if count[q] == 1:
                    queue.append(q)
        if len(peel_order) != len(encoded):
            return None  # peeling got stuck; caller retries

        array = [0] * m
        for idx, lone in reversed(peel_order):
            value = fingerprints[idx]
            for p in slots[idx]:
                if p != lone:
                    value ^= array[p]
            array[lone] = value
        return array

    def _build(self, encoded: List[bytes]) -> None:
        seg = self._segment_length
        # Start near the binary-fuse ratio (~1.125 slots/key) and grow by
        # one segment at a time if peeling keeps failing at that size.
        num_segments = math.ceil(1.125 * self._n / seg) + 2
        seed = 0
        while True:
            for _ in range(_MAX_SEEDS_PER_SIZE):
                array = self._try_build(encoded, seed, num_segments)
                if array is not None:
                    self._array = array
                    self._num_segments = num_segments
                    self._seed = seed
                    return
                seed += 1
            num_segments += 1

    # -- queries ----------------------------------------------------------

    def __contains__(self, item: Item) -> bool:
        data = _encode(item)
        if self._n == 0:
            return False
        positions, fingerprint = self._positions(
            data, self._seed, self._num_segments
        )
        value = 0
        for p in positions:
            value ^= self._array[p]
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
    def segment_length(self) -> int:
        return self._segment_length

    @property
    def num_segments(self) -> int:
        return self._num_segments

    @property
    def size(self) -> int:
        """Number of fingerprint slots in the array."""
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
            f"BinaryFuseFilter(n={self._n}, "
            f"fingerprint_bits={self._fingerprint_bits}, "
            f"slots={len(self._array)}, "
            f"bits_per_item={self.bits_per_item:.2f})"
        )
