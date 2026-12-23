"""MessagePack encoder/decoder, from scratch.

Implements the MessagePack spec types: positive/negative fixint,
uint8/16/32/64, int8/16/32/64, float32/64 (encoded as float64),
fixstr/str8/16/32, bin8/16/32, fixarray/array16/32,
fixmap/map16/32, and nil/true/false.  Integers always use the
smallest representation that fits.  The decoder rejects truncated
input, trailing bytes, the never-used ``0xc1`` byte, extension types
and duplicate/unhashable map keys, all with ``ValueError``.
"""

from __future__ import annotations

import struct

__all__ = ["encode", "decode", "encode_msgpack", "decode_msgpack"]

_MAX_DEPTH = 100
_INT64_MIN = -(2**63)
_UINT64_MAX = 2**64 - 1


def encode(obj):
    """Encode a Python object to MessagePack ``bytes``.

    Supports int, float, str, bytes/bytearray, list/tuple, dict
    (str/int/bool/None/float/bytes keys), bool and None.  Raises
    ``ValueError`` for unsupported types or out-of-range ints.
    """
    return _encode(obj, 0)


def _encode_int(value):
    if 0 <= value <= 0x7F:
        return bytes([value])                       # positive fixint
    if -32 <= value < 0:
        return bytes([0x100 + value])               # negative fixint
    if value >= 0:
        if value <= 0xFF:
            return b"\xcc" + value.to_bytes(1, "big")
        if value <= 0xFFFF:
            return b"\xcd" + value.to_bytes(2, "big")
        if value <= 0xFFFFFFFF:
            return b"\xce" + value.to_bytes(4, "big")
        if value <= _UINT64_MAX:
            return b"\xcf" + value.to_bytes(8, "big")
        raise ValueError(f"integer too large for MessagePack: {value}")
    if value >= -128:
        return b"\xd0" + value.to_bytes(1, "big", signed=True)
    if value >= -32768:
        return b"\xd1" + value.to_bytes(2, "big", signed=True)
    if value >= -(2**31):
        return b"\xd2" + value.to_bytes(4, "big", signed=True)
    if value >= _INT64_MIN:
        return b"\xd3" + value.to_bytes(8, "big", signed=True)
    raise ValueError(f"integer too small for MessagePack: {value}")


def _encode(obj, depth):
    if depth > _MAX_DEPTH:
        raise ValueError(f"nesting deeper than {_MAX_DEPTH} levels")
    if obj is None:
        return b"\xc0"
    if obj is False:
        return b"\xc2"
    if obj is True:
        return b"\xc3"
    if isinstance(obj, int):
        return _encode_int(obj)
    if isinstance(obj, float):
        return b"\xcb" + struct.pack(">d", obj)
    if isinstance(obj, str):
        data = obj.encode("utf-8")
        n = len(data)
        if n < 32:
            head = bytes([0xA0 | n])
        elif n <= 0xFF:
            head = b"\xd9" + n.to_bytes(1, "big")
        elif n <= 0xFFFF:
            head = b"\xda" + n.to_bytes(2, "big")
        else:
            head = b"\xdb" + n.to_bytes(4, "big")
        return head + data
    if isinstance(obj, (bytes, bytearray, memoryview)):
        data = bytes(obj)
        n = len(data)
        if n <= 0xFF:
            head = b"\xc4" + n.to_bytes(1, "big")
        elif n <= 0xFFFF:
            head = b"\xc5" + n.to_bytes(2, "big")
        else:
            head = b"\xc6" + n.to_bytes(4, "big")
        return head + data
    if isinstance(obj, (list, tuple)):
        n = len(obj)
        if n < 16:
            head = bytes([0x90 | n])
        elif n <= 0xFFFF:
            head = b"\xdc" + n.to_bytes(2, "big")
        else:
            head = b"\xdd" + n.to_bytes(4, "big")
        return head + b"".join(_encode(item, depth + 1) for item in obj)
    if isinstance(obj, dict):
        n = len(obj)
        if n < 16:
            head = bytes([0x80 | n])
        elif n <= 0xFFFF:
            head = b"\xde" + n.to_bytes(2, "big")
        else:
            head = b"\xdf" + n.to_bytes(4, "big")
        parts = [head]
        for key, value in obj.items():
            if not isinstance(key, (str, int, bool, float, bytes,
                                    bytearray)) and key is not None:
                raise ValueError(
                    f"unsupported map key type: {type(key).__name__}")
            parts.append(_encode(key, depth + 1))
            parts.append(_encode(value, depth + 1))
        return b"".join(parts)
    raise ValueError(f"unsupported type for MessagePack: {type(obj).__name__}")


class _Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, count):
        if self.pos + count > len(self.data):
            raise ValueError(
                f"truncated MessagePack: need {count} byte(s) at offset "
                f"{self.pos}, only {len(self.data) - self.pos} left")
        chunk = self.data[self.pos:self.pos + count]
        self.pos += count
        return chunk

    def uint(self, count):
        return int.from_bytes(self.read(count), "big")

    def sint(self, count):
        return int.from_bytes(self.read(count), "big", signed=True)


def decode(data):
    """Decode MessagePack ``bytes`` to a Python object.

    Raises ``ValueError`` for truncated input, trailing bytes,
    unknown/extension type bytes, invalid UTF-8 in strings and
    duplicate/unhashable map keys.
    """
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    if not data:
        raise ValueError("truncated MessagePack: empty input")
    reader = _Reader(data)
    value = _decode(reader, 0)
    if reader.pos != len(data):
        raise ValueError(
            f"trailing bytes after MessagePack value: "
            f"{len(data) - reader.pos} extra byte(s) at offset {reader.pos}")
    return value


def _decode(reader, depth):
    if depth > _MAX_DEPTH:
        raise ValueError(f"nesting deeper than {_MAX_DEPTH} levels")
    marker = reader.read(1)[0]
    if marker <= 0x7F:
        return marker                               # positive fixint
    if marker >= 0xE0:
        return marker - 0x100                       # negative fixint
    if 0xA0 <= marker <= 0xBF:
        return _decode_str(reader, marker & 0x1F)   # fixstr
    if 0x90 <= marker <= 0x9F:
        return _decode_array(reader, marker & 0x0F, depth)
    if 0x80 <= marker <= 0x8F:
        return _decode_map(reader, marker & 0x0F, depth)
    if marker == 0xC0:
        return None
    if marker == 0xC2:
        return False
    if marker == 0xC3:
        return True
    if marker == 0xC4:
        return reader.read(reader.uint(1))          # bin8
    if marker == 0xC5:
        return reader.read(reader.uint(2))          # bin16
    if marker == 0xC6:
        return reader.read(reader.uint(4))          # bin32
    if marker == 0xCA:
        return struct.unpack(">f", reader.read(4))[0]
    if marker == 0xCB:
        return struct.unpack(">d", reader.read(8))[0]
    if marker == 0xCC:
        return reader.uint(1)
    if marker == 0xCD:
        return reader.uint(2)
    if marker == 0xCE:
        return reader.uint(4)
    if marker == 0xCF:
        return reader.uint(8)
    if marker == 0xD0:
        return reader.sint(1)
    if marker == 0xD1:
        return reader.sint(2)
    if marker == 0xD2:
        return reader.sint(4)
    if marker == 0xD3:
        return reader.sint(8)
    if marker == 0xD9:
        return _decode_str(reader, reader.uint(1))  # str8
    if marker == 0xDA:
        return _decode_str(reader, reader.uint(2))  # str16
    if marker == 0xDB:
        return _decode_str(reader, reader.uint(4))  # str32
    if marker == 0xDC:
        return _decode_array(reader, reader.uint(2), depth)
    if marker == 0xDD:
        return _decode_array(reader, reader.uint(4), depth)
    if marker == 0xDE:
        return _decode_map(reader, reader.uint(2), depth)
    if marker == 0xDF:
        return _decode_map(reader, reader.uint(4), depth)
    if marker == 0xC1:
        raise ValueError("0xc1 is never used in MessagePack")
    raise ValueError(
        f"unsupported MessagePack type byte 0x{marker:02x} "
        f"(extension types are not supported)")


def _decode_str(reader, length):
    raw = reader.read(length)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("string is not valid UTF-8") from None


def _decode_array(reader, count, depth):
    return [_decode(reader, depth + 1) for _ in range(count)]


def _decode_map(reader, count, depth):
    result = {}
    for _ in range(count):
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


encode_msgpack = encode
decode_msgpack = decode
