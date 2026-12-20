"""Delta + zigzag + varint encoding for integer sequences.

Slowly-changing sequences (timestamps, sensor readings, sorted ids)
compress well in three steps, the same stack Protocol Buffers and
columnar formats use:

1. **Delta**: store the first value, then each difference.
2. **Zigzag**: map signed ints to unsigned (0, -1, 1, -2, 2 ->
   0, 1, 2, 3, 4) so small magnitudes stay small.
3. **Varint**: 7 bits per byte, little-endian groups, high bit set
   on every byte except the last.

``encode_sequence`` prefixes the element count as a varint so
``decode_sequence`` knows exactly how many values to read and can
reject truncated or trailing data.
"""


def _validate_int(value, name="value"):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _validate_sequence(values, name="values"):
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple of integers")
    return [_validate_int(v, f"{name}[{i}]") for i, v in enumerate(values)]


def delta_encode(values):
    """First value as-is, then successive differences. ``[]`` stays ``[]``."""
    values = _validate_sequence(values)
    if not values:
        return []
    return [values[0]] + [b - a for a, b in zip(values, values[1:])]


def delta_decode(deltas):
    """Inverse of :func:`delta_encode` (prefix sums)."""
    deltas = _validate_sequence(deltas, "deltas")
    out, total = [], 0
    for delta in deltas:
        total += delta
        out.append(total)
    return out


def zigzag_encode(value):
    """Map a signed int to unsigned: 0,-1,1,-2,2 -> 0,1,2,3,4."""
    _validate_int(value)
    return (value << 1) if value >= 0 else ((-value << 1) - 1)


def zigzag_decode(value):
    """Inverse of :func:`zigzag_encode`; input must be non-negative."""
    _validate_int(value)
    if value < 0:
        raise ValueError(f"zigzag-encoded value must be non-negative, got {value}")
    return (value >> 1) if value % 2 == 0 else -((value + 1) >> 1)


def varint_encode(value):
    """Encode a non-negative int as a base-128 varint (LEB128)."""
    _validate_int(value)
    if value < 0:
        raise ValueError(
            f"varint can only encode non-negative integers, got {value} "
            f"(zigzag-encode signed values first)")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def varint_decode(data, offset=0):
    """Decode one varint from ``data[offset:]``; return ``(value, next_offset)``."""
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes, got {type(data).__name__}")
    _validate_int(offset, "offset")
    if not 0 <= offset < len(data):
        raise ValueError(f"offset {offset} outside data of length {len(data)}")
    value, shift, pos = 0, 0, offset
    while True:
        if pos >= len(data):
            raise ValueError("truncated varint: continuation bit set at end of data")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def encode_sequence(values):
    """Delta+zigzag+varint encode a sequence, with a varint count header."""
    values = _validate_sequence(values)
    parts = [varint_encode(len(values))]
    parts += [varint_encode(zigzag_encode(d)) for d in delta_encode(values)]
    return b"".join(parts)


def decode_sequence(data):
    """Inverse of :func:`encode_sequence`; rejects truncated/trailing bytes."""
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes, got {type(data).__name__}")
    if not data:
        raise ValueError("data must not be empty (missing count header)")
    count, pos = varint_decode(data, 0)
    deltas = []
    for i in range(count):
        if pos >= len(data):
            raise ValueError(
                f"truncated sequence: header promises {count} values, "
                f"data ended after {i}")
        raw, pos = varint_decode(data, pos)
        deltas.append(zigzag_decode(raw))
    if pos != len(data):
        raise ValueError(
            f"{len(data) - pos} trailing byte(s) after {count} values")
    return delta_decode(deltas)


def analyze(values):
    """Encoded size vs. naive 8-bytes-per-int, plus round-trip check."""
    values = _validate_sequence(values)
    encoded = encode_sequence(values)
    naive = 8 * len(values)
    return {
        "count": len(values),
        "deltas": delta_encode(values),
        "encoded_size": len(encoded),
        "naive_size": naive,
        "compression_ratio": (len(encoded) / naive) if naive else 0.0,
        "round_trip_ok": decode_sequence(encoded) == values,
        "encoded": encoded,
    }
