"""LEB128 varint codec (protobuf-style), from scratch.

Unsigned values (0 .. 2**64-1) are written 7 bits per byte,
least-significant group first, with the high bit set on every byte
except the last.  Signed values (-2**63 .. 2**63-1) go through
zigzag mapping first, so small magnitudes of either sign stay short
(-1 -> 1, 1 -> 2, -2 -> 3, ...).  Decoders reject truncated input,
encodings longer than 10 bytes, values that overflow 64 bits, and
(by default) non-canonical overlong encodings such as ``80 00``
for 0; pass ``allow_noncanonical=True`` to accept those.
"""

from __future__ import annotations

__all__ = [
    "encode_unsigned", "decode_unsigned",
    "encode_signed", "decode_signed",
    "zigzag_encode", "zigzag_decode",
    "encoded_length", "encode_list", "decode_list",
]

_UINT64_MAX = 2**64 - 1
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_MAX_BYTES = 10  # ceil(64 / 7)


def _check_int(value, name="value"):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    return value


def zigzag_encode(value):
    """Map a signed 64-bit int to an unsigned 64-bit int."""
    _check_int(value)
    if not _INT64_MIN <= value <= _INT64_MAX:
        raise ValueError(f"signed value out of 64-bit range: {value}")
    return (value << 1) ^ (value >> 63)


def zigzag_decode(value):
    """Inverse of :func:`zigzag_encode`."""
    _check_int(value)
    if not 0 <= value <= _UINT64_MAX:
        raise ValueError(f"unsigned value out of 64-bit range: {value}")
    return (value >> 1) ^ -(value & 1)


def encode_unsigned(value):
    """Encode an unsigned 64-bit int as LEB128 ``bytes``."""
    _check_int(value)
    if not 0 <= value <= _UINT64_MAX:
        raise ValueError(f"unsigned value out of 64-bit range: {value}")
    out = bytearray()
    while True:
        group = value & 0x7F
        value >>= 7
        if value:
            out.append(group | 0x80)
        else:
            out.append(group)
            return bytes(out)


def encode_signed(value):
    """Encode a signed 64-bit int as zigzag + LEB128 ``bytes``."""
    return encode_unsigned(zigzag_encode(value))


def decode_unsigned(data, offset=0, allow_noncanonical=False):
    """Decode one unsigned varint from *data* at *offset*.

    Returns ``(value, next_offset)`` so callers can walk a buffer of
    concatenated varints.  Raises ``ValueError`` on truncated input,
    overflow past 64 bits, or (unless *allow_noncanonical*) an
    overlong encoding that uses more bytes than necessary.
    """
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    _check_int(offset, "offset")
    if not 0 <= offset <= len(data):
        raise ValueError(f"offset {offset} out of range for {len(data)} bytes")
    result = 0
    shift = 0
    pos = offset
    while True:
        if pos >= len(data):
            raise ValueError(
                f"truncated varint at offset {offset}: "
                "continuation bit set but input ended")
        byte = data[pos]
        pos += 1
        if shift == 63 and byte > 1:
            # 10th byte may only contribute the single top bit.
            raise ValueError("varint overflows 64 bits")
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            break
        shift += 7
        if shift >= 70:
            raise ValueError("varint overflows 64 bits (more than 10 bytes)")
    if not allow_noncanonical and pos - offset != encoded_length(result):
        raise ValueError(
            f"non-canonical varint encoding of {result}: "
            f"{pos - offset} bytes, shortest form is "
            f"{encoded_length(result)}")
    return result, pos


def decode_signed(data, offset=0, allow_noncanonical=False):
    """Decode one zigzag signed varint; returns ``(value, next_offset)``."""
    raw, pos = decode_unsigned(data, offset, allow_noncanonical)
    return zigzag_decode(raw), pos


def encoded_length(value, signed=False):
    """Number of bytes *value* takes when encoded."""
    if signed:
        value = zigzag_encode(value)
    else:
        _check_int(value)
        if not 0 <= value <= _UINT64_MAX:
            raise ValueError(f"unsigned value out of 64-bit range: {value}")
    length = 1
    while value >= 0x80:
        value >>= 7
        length += 1
    return length


def encode_list(values, signed=False):
    """Encode a sequence of ints as concatenated varints."""
    encode = encode_signed if signed else encode_unsigned
    return b"".join(encode(value) for value in values)


def decode_list(data, signed=False, allow_noncanonical=False):
    """Decode concatenated varints back to a list of ints.

    The whole buffer must be consumed; a truncated final varint
    raises ``ValueError``.
    """
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    decode = decode_signed if signed else decode_unsigned
    values = []
    pos = 0
    while pos < len(data):
        value, pos = decode(data, pos, allow_noncanonical)
        values.append(value)
    return values
