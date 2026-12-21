"""Snappy-style block compression for bytes.

Implements the Snappy framing for a single block: a varint preamble
holding the uncompressed length, followed by a sequence of elements
whose low two tag bits select the kind:

- ``00`` literal: raw bytes follow; length-1 in the top 6 tag bits,
  or 59+extra-bytes marker with the length stored little-endian.
- ``01`` copy, 1-byte offset: length 4-11, offset < 2048.
- ``10`` copy, 2-byte offset: length 1-64, offset little-endian.
- ``11`` copy, 4-byte offset: length 1-64 (decoded, not emitted).

The compressor finds matches with a hash table of 4-byte sequences
(last position seen), extends them greedily (overlapping copies are
allowed, so runs compress well), and emits literals for the rest.
Standard library only.
"""

from __future__ import annotations

_MAX_OFFSET = 0xFFFF          # largest offset we emit (copy-2)
_MIN_MATCH = 4
_MAX_COPY_LENGTH = 64
_HASH_BITS = 14
_HASH_SIZE = 1 << _HASH_BITS


def _check_bytes(data, name="data"):
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    if not isinstance(data, bytes):
        raise TypeError(f"{name} must be bytes, got {type(data).__name__}")
    return data


def encode_varint(value):
    """Encode a non-negative int as a little-endian base-128 varint."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("value must be an int")
    if value < 0:
        raise ValueError(f"varint value must be non-negative, got {value}")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def decode_varint(data, offset=0):
    """Decode a varint at ``offset``; return (value, next_offset)."""
    data = _check_bytes(data)
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise TypeError("offset must be an int")
    if offset < 0 or offset > len(data):
        raise ValueError(f"offset {offset} out of range for "
                         f"{len(data)} bytes")
    value = 0
    shift = 0
    pos = offset
    while True:
        if pos >= len(data):
            raise ValueError("truncated varint")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint is too long")


def _emit_literal(out, literal):
    length = len(literal)
    if length == 0:
        return
    if length <= 60:
        out.append(((length - 1) << 2) | 0)
    else:
        extra = max(1, ((length - 1).bit_length() + 7) // 8)
        out.append(((59 + extra) << 2) | 0)
        out += (length - 1).to_bytes(extra, "little")
    out += literal


def _emit_copy(out, offset, length):
    """Emit copy elements for a match, splitting into <=64 chunks."""
    while length > 0:
        chunk = min(length, _MAX_COPY_LENGTH)
        # A leftover of 1-3 cannot be a copy-1; shrink this chunk so
        # the remainder is either 0 or >= 4 when possible.
        if 0 < length - chunk < _MIN_MATCH and chunk > _MIN_MATCH:
            chunk -= _MIN_MATCH - (length - chunk)
        if _MIN_MATCH <= chunk <= 11 and offset < 2048:
            out.append(1 | ((chunk - 4) << 2) | ((offset >> 8) << 5))
            out.append(offset & 0xFF)
        else:
            out.append(2 | ((chunk - 1) << 2))
            out += offset.to_bytes(2, "little")
        length -= chunk


def _hash4(data, pos):
    word = int.from_bytes(data[pos:pos + 4], "little")
    return ((word * 0x1E35A7BD) >> (32 - _HASH_BITS)) & (_HASH_SIZE - 1)


def compress(data):
    """Compress bytes into a Snappy block (varint length + elements)."""
    data = _check_bytes(data)
    out = bytearray(encode_varint(len(data)))
    n = len(data)
    table = [-1] * _HASH_SIZE
    literal_start = 0
    pos = 0
    while pos + _MIN_MATCH <= n:
        slot = _hash4(data, pos)
        candidate = table[slot]
        table[slot] = pos
        if candidate >= 0 and pos - candidate <= _MAX_OFFSET and \
                data[candidate:candidate + 4] == data[pos:pos + 4]:
            length = _MIN_MATCH
            while pos + length < n and \
                    data[candidate + length] == data[pos + length]:
                length += 1
            _emit_literal(out, data[literal_start:pos])
            _emit_copy(out, pos - candidate, length)
            pos += length
            literal_start = pos
            # Seed the table near the end of the match so following
            # data can match against it.
            if pos - 1 + _MIN_MATCH <= n and pos >= 1:
                table[_hash4(data, pos - 1)] = pos - 1
        else:
            pos += 1
    _emit_literal(out, data[literal_start:])
    return bytes(out)


def decompress(data):
    """Decompress a Snappy block produced by :func:`compress`."""
    data = _check_bytes(data)
    if not data:
        raise ValueError("compressed data is empty (missing varint length)")
    expected, pos = decode_varint(data, 0)
    out = bytearray()
    while pos < len(data):
        tag = data[pos]
        pos += 1
        kind = tag & 0b11
        if kind == 0:  # literal
            length_field = tag >> 2
            if length_field < 60:
                length = length_field + 1
            else:
                extra = length_field - 59
                if pos + extra > len(data):
                    raise ValueError("truncated literal length")
                length = int.from_bytes(data[pos:pos + extra],
                                        "little") + 1
                pos += extra
            if pos + length > len(data):
                raise ValueError("truncated literal bytes")
            out += data[pos:pos + length]
            pos += length
        else:  # copy
            if kind == 1:
                length = ((tag >> 2) & 0b111) + 4
                if pos >= len(data):
                    raise ValueError("truncated copy-1 offset")
                offset = ((tag >> 5) << 8) | data[pos]
                pos += 1
            elif kind == 2:
                length = (tag >> 2) + 1
                if pos + 2 > len(data):
                    raise ValueError("truncated copy-2 offset")
                offset = int.from_bytes(data[pos:pos + 2], "little")
                pos += 2
            else:
                length = (tag >> 2) + 1
                if pos + 4 > len(data):
                    raise ValueError("truncated copy-4 offset")
                offset = int.from_bytes(data[pos:pos + 4], "little")
                pos += 4
            if offset == 0:
                raise ValueError("copy offset must be at least 1")
            if offset > len(out):
                raise ValueError(
                    f"copy offset {offset} exceeds {len(out)} bytes "
                    "produced so far")
            for _ in range(length):
                out.append(out[-offset])
        if len(out) > expected:
            raise ValueError(
                f"decompressed data exceeds declared length {expected}")
    if len(out) != expected:
        raise ValueError(
            f"decompressed length {len(out)} does not match declared "
            f"length {expected}")
    return bytes(out)


def compression_ratio(original, compressed):
    """Return len(compressed) / len(original); < 1 means it shrank."""
    original = _check_bytes(original, "original")
    compressed = _check_bytes(compressed, "compressed")
    if not original:
        raise ValueError("original must be non-empty to compute a ratio")
    return len(compressed) / len(original)
