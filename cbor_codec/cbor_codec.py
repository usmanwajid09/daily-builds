"""CBOR (RFC 8949) encoder/decoder, from scratch.

Supports major types 0-7: unsigned/negative integers, byte strings,
text strings, arrays, maps, tags (via :class:`Tag`), simple values
``False``/``True``/``None`` and IEEE-754 floats.  Encoding is
deterministic: integers and lengths always use the shortest form,
floats are written as float64, and map entries are sorted by the
encoded bytes of their keys.  The decoder accepts float16/32/64 but
rejects indefinite-length items, truncated input, trailing bytes,
invalid UTF-8, duplicate map keys and unassigned simple values.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

__all__ = ["Tag", "encode", "decode", "encode_cbor", "decode_cbor"]

_MAX_DEPTH = 100
_UINT64_MAX = 2**64 - 1


@dataclass(frozen=True)
class Tag:
    """A CBOR tag (major type 6): a tag number wrapping a value."""

    tag: int
    value: object

    def __post_init__(self):
        if isinstance(self.tag, bool) or not isinstance(self.tag, int):
            raise ValueError(f"tag must be an int, got {type(self.tag).__name__}")
        if not 0 <= self.tag <= _UINT64_MAX:
            raise ValueError(f"tag out of range: {self.tag}")


def _head(major, arg):
    """Encode a major-type head with the shortest argument form."""
    if arg < 24:
        return bytes([(major << 5) | arg])
    if arg <= 0xFF:
        return bytes([(major << 5) | 24, arg])
    if arg <= 0xFFFF:
        return bytes([(major << 5) | 25]) + arg.to_bytes(2, "big")
    if arg <= 0xFFFFFFFF:
        return bytes([(major << 5) | 26]) + arg.to_bytes(4, "big")
    if arg <= _UINT64_MAX:
        return bytes([(major << 5) | 27]) + arg.to_bytes(8, "big")
    raise ValueError(f"argument too large for CBOR head: {arg}")


def encode(obj):
    """Encode a Python object to deterministic CBOR ``bytes``.

    Supports int, bytes/bytearray, str, list/tuple, dict (str/int keys,
    also bool/None/float/bytes), bool, None, float and :class:`Tag`.
    Raises ``ValueError`` for unsupported types or out-of-range ints.
    """
    return _encode(obj, 0)


def _encode(obj, depth):
    if depth > _MAX_DEPTH:
        raise ValueError(f"nesting deeper than {_MAX_DEPTH} levels")
    # bool is a subclass of int, so it must be checked first.
    if obj is False:
        return b"\xf4"
    if obj is True:
        return b"\xf5"
    if obj is None:
        return b"\xf6"
    if isinstance(obj, int):
        if obj >= 0:
            if obj > _UINT64_MAX:
                raise ValueError(f"integer too large for CBOR: {obj}")
            return _head(0, obj)
        arg = -1 - obj
        if arg > _UINT64_MAX:
            raise ValueError(f"integer too small for CBOR: {obj}")
        return _head(1, arg)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        data = bytes(obj)
        return _head(2, len(data)) + data
    if isinstance(obj, str):
        data = obj.encode("utf-8")
        return _head(3, len(data)) + data
    if isinstance(obj, (list, tuple)):
        return _head(4, len(obj)) + b"".join(
            _encode(item, depth + 1) for item in obj)
    if isinstance(obj, dict):
        pairs = []
        for key, value in obj.items():
            if not isinstance(key, (str, int, bool, float, bytes,
                                    bytearray)) and key is not None:
                raise ValueError(
                    f"unsupported map key type: {type(key).__name__}")
            pairs.append((_encode(key, depth + 1),
                          _encode(value, depth + 1)))
        pairs.sort(key=lambda pair: pair[0])  # deterministic ordering
        return _head(5, len(pairs)) + b"".join(k + v for k, v in pairs)
    if isinstance(obj, Tag):
        return _head(6, obj.tag) + _encode(obj.value, depth + 1)
    if isinstance(obj, float):
        return b"\xfb" + struct.pack(">d", obj)
    raise ValueError(f"unsupported type for CBOR: {type(obj).__name__}")


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, count):
        if self.pos + count > len(self.data):
            raise ValueError(
                f"truncated CBOR: need {count} byte(s) at offset "
                f"{self.pos}, only {len(self.data) - self.pos} left")
        chunk = self.data[self.pos:self.pos + count]
        self.pos += count
        return chunk

    def argument(self, info):
        if info < 24:
            return info
        if info == 24:
            return self.read(1)[0]
        if info == 25:
            return int.from_bytes(self.read(2), "big")
        if info == 26:
            return int.from_bytes(self.read(4), "big")
        if info == 27:
            return int.from_bytes(self.read(8), "big")
        if info == 31:
            raise ValueError("indefinite-length CBOR items are not supported")
        raise ValueError(f"reserved additional information value: {info}")


def decode(data):
    """Decode CBOR ``bytes`` to a Python object.

    Raises ``ValueError`` for truncated input, trailing bytes,
    indefinite-length items, invalid UTF-8 in text strings,
    duplicate/unhashable map keys and unassigned simple values.
    """
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    if not data:
        raise ValueError("truncated CBOR: empty input")
    reader = _Reader(data)
    value = _decode(reader, 0)
    if reader.pos != len(data):
        raise ValueError(
            f"trailing bytes after CBOR item: {len(data) - reader.pos} "
            f"extra byte(s) at offset {reader.pos}")
    return value


def _decode(reader, depth):
    if depth > _MAX_DEPTH:
        raise ValueError(f"nesting deeper than {_MAX_DEPTH} levels")
    initial = reader.read(1)[0]
    major, info = initial >> 5, initial & 0x1F
    if major == 7:
        return _decode_simple(reader, info)
    arg = reader.argument(info)
    if major == 0:
        return arg
    if major == 1:
        return -1 - arg
    if major == 2:
        return reader.read(arg)
    if major == 3:
        raw = reader.read(arg)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise ValueError("text string is not valid UTF-8") from None
    if major == 4:
        return [_decode(reader, depth + 1) for _ in range(arg)]
    if major == 5:
        result = {}
        for _ in range(arg):
            key = _decode(reader, depth + 1)
            value = _decode(reader, depth + 1)
            try:
                duplicate = key in result
            except TypeError:
                raise ValueError(
                    f"unhashable map key type: {type(key).__name__}") from None
            if duplicate:
                raise ValueError(f"duplicate map key: {key!r}")
            result[key] = value
        return result
    # major == 6: tag wrapping the following item
    return Tag(arg, _decode(reader, depth + 1))


def _decode_simple(reader, info):
    if info == 20:
        return False
    if info == 21:
        return True
    if info == 22:
        return None
    if info == 23:
        raise ValueError("CBOR 'undefined' simple value is not supported")
    if info == 24:
        value = reader.read(1)[0]
        raise ValueError(f"unassigned simple value: {value}")
    if info == 25:
        return struct.unpack(">e", reader.read(2))[0]
    if info == 26:
        return struct.unpack(">f", reader.read(4))[0]
    if info == 27:
        return struct.unpack(">d", reader.read(8))[0]
    if info == 31:
        raise ValueError("unexpected CBOR 'break' stop code")
    raise ValueError(f"reserved additional information value: {info}")


encode_cbor = encode
decode_cbor = decode
