"""Golomb-coded set (GCS): a static approximate set as a bitstream.

A Golomb-coded set (used e.g. by Bitcoin BIP 158 compact block filters)
stores a set of keys in about ``p + 2`` bits per key with false-positive
rate about ``2**-p`` -- a little more space than a ribbon filter, but the
encoding is beautifully simple:

1. Hash every key into the range ``[0, n * 2**p)`` and sort the values.
   The gaps between consecutive values are geometrically distributed
   with mean ``2**p``, which is exactly what Golomb coding compresses
   best.
2. Encode each gap ``g`` (here ``g = value - previous - 1 >= 0``) with
   Golomb-Rice coding with parameter ``p``: the quotient ``g >> p`` in
   unary, then the low ``p`` bits of ``g`` verbatim.
3. To query a key, hash it to a value ``v`` and decode the stream,
   accumulating values until reaching or passing ``v``; the key is
   (probably) present iff some decoded value equals ``v`` exactly.

There are no false negatives: every inserted key's hashed value is in
the stream.  A non-member collides only if its hashed value happens to
equal one of the ``n`` stored values out of ``n * 2**p`` possibilities,
probability about ``2**-p``.

The encoded form is a real packed ``bytes`` object (see
:meth:`GolombCodedSet.to_bytes`), so the bits-per-item figure reported
is honest.  Items may be ``str``, ``int`` or ``bytes``; duplicates are
ignored.  Only the standard library is used.
"""

from __future__ import annotations

import hashlib
from typing import Iterable, List, Union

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


def _hash64(data: bytes) -> int:
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return int.from_bytes(digest, "little")


class _BitWriter:
    """Accumulates bits MSB-first into a bytearray."""

    def __init__(self) -> None:
        self._bytes = bytearray()
        self._current = 0
        self._used = 0  # bits filled in _current
        self.bit_length = 0

    def write_bit(self, bit: int) -> None:
        self._current = (self._current << 1) | bit
        self._used += 1
        self.bit_length += 1
        if self._used == 8:
            self._bytes.append(self._current)
            self._current = 0
            self._used = 0

    def write_bits(self, value: int, count: int) -> None:
        for shift in range(count - 1, -1, -1):
            self.write_bit((value >> shift) & 1)

    def write_unary(self, quotient: int) -> None:
        """Unary code: ``quotient`` ones followed by a zero."""
        for _ in range(quotient):
            self.write_bit(1)
        self.write_bit(0)

    def to_bytes(self) -> bytes:
        if self._used:
            return bytes(self._bytes) + bytes(
                [self._current << (8 - self._used)]
            )
        return bytes(self._bytes)


class GolombCodedSet:
    """Static approximate set stored as a Golomb-Rice coded bitstream.

    Parameters
    ----------
    items:
        The keys to store.  Duplicates are ignored.
    p:
        Golomb parameter, 1..24.  False-positive rate is about
        ``2**-p`` and space is about ``p + 2`` bits per key.
    """

    def __init__(self, items: Iterable[Item], p: int = 10) -> None:
        if isinstance(p, bool) or not isinstance(p, int):
            raise TypeError("p must be an int")
        if not 1 <= p <= 24:
            raise ValueError(f"p must be in [1, 24], got {p}")
        if isinstance(items, (str, bytes)):
            raise TypeError("items must be an iterable of items, not a string")
        encoded_items = [_encode(it) for it in items]
        unique = list(dict.fromkeys(encoded_items))
        self._p = p
        self._n = len(unique)
        # Hash into [0, n * 2**p); distinct keys may collide on a value,
        # in which case the value is stored once (still no false negatives).
        modulus = self._n << p
        values = sorted({_hash64(data) % modulus for data in unique}) \
            if self._n else []
        self._num_values = len(values)
        writer = _BitWriter()
        previous = -1
        for value in values:
            gap = value - previous - 1
            writer.write_unary(gap >> p)
            writer.write_bits(gap & ((1 << p) - 1), p)
            previous = value
        self._data = writer.to_bytes()
        self._bit_length = writer.bit_length

    # -- decoding ----------------------------------------------------------

    def _iter_values(self):
        """Yield the stored hashed values in increasing order.

        Decoding walks the packed bytes as a '0'/'1' string: a unary
        quotient is a run of ones ending in a zero, followed by ``p``
        remainder bits.  (The stored form is the packed ``bytes``;
        the string is just a convenient decoding view of it.)
        """
        if self._num_values == 0:
            return
        bits = bin(int.from_bytes(self._data, "big"))[2:]
        bits = bits.zfill(len(self._data) * 8)[: self._bit_length]
        pos = 0
        previous = -1
        for _ in range(self._num_values):
            zero = bits.find("0", pos)
            if zero == -1 or zero + 1 + self._p > self._bit_length:
                raise ValueError("corrupt Golomb-coded stream")
            quotient = zero - pos
            pos = zero + 1
            remainder = int(bits[pos:pos + self._p], 2)
            pos += self._p
            previous = previous + ((quotient << self._p) | remainder) + 1
            yield previous

    def decode_values(self) -> List[int]:
        """All stored hashed values, sorted (mainly for inspection/tests)."""
        return list(self._iter_values())

    def _hashed_value(self, item: Item) -> int:
        return _hash64(_encode(item)) % (self._n << self._p)

    # -- queries -----------------------------------------------------------

    def __contains__(self, item: Item) -> bool:
        # Validate/hash first so bad items raise even for an empty set.
        if self._n == 0:
            _encode(item)
            return False
        target = self._hashed_value(item)
        for value in self._iter_values():
            if value == target:
                return True
            if value > target:
                return False  # sorted: no later value can match
        return False

    def contains(self, item: Item) -> bool:
        """Return True if ``item`` is (probably) in the set."""
        return item in self

    def __len__(self) -> int:
        """Number of distinct keys stored."""
        return self._n

    @property
    def p(self) -> int:
        return self._p

    @property
    def num_values(self) -> int:
        """Stored hashed values (<= len, less if hash values collided)."""
        return self._num_values

    @property
    def bit_length(self) -> int:
        """Exact length of the encoded stream in bits."""
        return self._bit_length

    @property
    def bits_per_item(self) -> float:
        """Encoded bits per stored key (0.0 for an empty set)."""
        if self._n == 0:
            return 0.0
        return self._bit_length / self._n

    @property
    def expected_false_positive_rate(self) -> float:
        return 2.0 ** -self._p

    def to_bytes(self) -> bytes:
        """The packed Golomb-Rice bitstream."""
        return self._data

    def __repr__(self) -> str:
        return (
            f"GolombCodedSet(n={self._n}, p={self._p}, "
            f"bits={self._bit_length}, "
            f"bits_per_item={self.bits_per_item:.2f})"
        )
