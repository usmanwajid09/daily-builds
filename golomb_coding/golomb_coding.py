"""Golomb and Rice coding for non-negative integers.

Golomb coding compresses non-negative integers that follow a
geometric distribution (small values common, large values rare) —
the entropy code behind FLAC audio and JPEG-LS.  With parameter
``m``, a value ``v`` is split into quotient ``q = v // m`` and
remainder ``r = v % m``: ``q`` is written in unary (``q`` ones then
a zero) and ``r`` in truncated binary.  Rice coding is the special
case ``m = 2**k``, where the remainder is simply ``k`` plain bits.

Codes are prefix-free, so a concatenated bitstring decodes
unambiguously.  ``encode``/``decode`` work on ``'0'``/``'1'``
strings; ``encode_to_bytes``/``decode_bytes`` pack bits MSB-first
into bytes (decoding bytes needs the value count, since the final
byte is zero-padded).
"""

from __future__ import annotations

__all__ = [
    "encode_value",
    "encode",
    "decode",
    "encode_to_bytes",
    "decode_bytes",
    "encode_rice",
    "decode_rice",
    "suggest_m",
]

_MAX_M = 2**31
_MAX_K = 31


def _validate_m(m):
    if isinstance(m, bool) or not isinstance(m, int):
        raise ValueError(f"m must be an integer, got {m!r}")
    if m < 1:
        raise ValueError(f"m must be at least 1, got {m}")
    if m > _MAX_M:
        raise ValueError(f"m must be at most {_MAX_M}, got {m}")
    return m


def _validate_k(k):
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"k must be an integer, got {k!r}")
    if not 0 <= k <= _MAX_K:
        raise ValueError(f"k must be between 0 and {_MAX_K}, got {k}")
    return k


def _validate_value(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"value must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(
            f"Golomb coding only supports non-negative integers, "
            f"got {value}")
    return value


def _validate_values(values):
    if isinstance(values, (str, bytes)):
        raise ValueError(
            f"values must be an iterable of integers, got {values!r}")
    try:
        items = list(values)
    except TypeError:
        raise ValueError(
            f"values must be an iterable of integers, got {values!r}"
        ) from None
    return [_validate_value(v) for v in items]


def _validate_bits(bits):
    if not isinstance(bits, str):
        raise ValueError(f"bits must be a '0'/'1' string, got {bits!r}")
    bad = set(bits) - {"0", "1"}
    if bad:
        raise ValueError(f"bits may only contain '0' and '1', got {bits!r}")
    return bits


def encode_value(value, m):
    """Encode one non-negative integer with Golomb parameter ``m``.

    >>> encode_value(42, 10)
    '11110010'
    """
    _validate_value(value)
    _validate_m(m)
    q, r = divmod(value, m)
    unary = "1" * q + "0"
    if m == 1:
        return unary
    b = (m - 1).bit_length()          # ceil(log2(m))
    cutoff = (1 << b) - m
    if r < cutoff:
        remainder = format(r, f"0{b - 1}b") if b > 1 else ""
    else:
        remainder = format(r + cutoff, f"0{b}b")
    return unary + remainder


def encode(values, m):
    """Encode an iterable of non-negative integers to a bitstring."""
    _validate_m(m)
    return "".join(encode_value(v, m) for v in _validate_values(values))


def _decode_one(bits, pos, m):
    """Decode one value at ``pos``; return (value, next_pos)."""
    q = 0
    while pos < len(bits) and bits[pos] == "1":
        q += 1
        pos += 1
    if pos >= len(bits):
        raise ValueError("truncated bitstring: unterminated unary quotient")
    pos += 1  # skip the terminating zero
    if m == 1:
        return q, pos
    b = (m - 1).bit_length()
    cutoff = (1 << b) - m
    if cutoff == 0:
        # m is a power of two: remainder is exactly b bits.
        if pos + b > len(bits):
            raise ValueError("truncated bitstring: incomplete remainder")
        r = int(bits[pos:pos + b], 2) if b else 0
        return q * m + r, pos + b
    if pos + (b - 1) > len(bits):
        raise ValueError("truncated bitstring: incomplete remainder")
    head = int(bits[pos:pos + b - 1], 2) if b > 1 else 0
    if head < cutoff:
        return q * m + head, pos + b - 1
    if pos + b > len(bits):
        raise ValueError("truncated bitstring: incomplete remainder")
    r = int(bits[pos:pos + b], 2) - cutoff
    return q * m + r, pos + b


def decode(bits, m, count=None):
    """Decode a bitstring produced by :func:`encode` back to a list.

    Without ``count`` the whole string must be consumed exactly;
    trailing or truncated bits raise ``ValueError``.  With ``count``
    exactly that many values are decoded and any remaining bits
    (e.g. byte padding) are ignored.
    """
    _validate_m(m)
    _validate_bits(bits)
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError(f"count must be an integer or None, got {count!r}")
        if count < 0:
            raise ValueError(f"count must be at least 0, got {count}")
    values = []
    pos = 0
    while pos < len(bits) and (count is None or len(values) < count):
        value, pos = _decode_one(bits, pos, m)
        values.append(value)
    if count is not None and len(values) < count:
        raise ValueError(
            f"bitstring ended after {len(values)} values, "
            f"expected {count}")
    return values


def encode_to_bytes(values, m):
    """Encode values and pack the bits MSB-first into ``bytes``.

    The final byte is zero-padded; pass the value count to
    :func:`decode_bytes` to recover the values.
    """
    bits = encode(values, m)
    padding = (-len(bits)) % 8
    bits += "0" * padding
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))


def decode_bytes(data, m, count):
    """Decode ``count`` values from bytes made by :func:`encode_to_bytes`."""
    _validate_m(m)
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError(f"data must be bytes, got {data!r}")
    bits = "".join(format(byte, "08b") for byte in bytes(data))
    return decode(bits, m, count=count)


def encode_rice(values, k):
    """Rice-encode values (Golomb with ``m = 2**k``) to a bitstring."""
    _validate_k(k)
    return encode(values, 1 << k)


def decode_rice(bits, k, count=None):
    """Decode a Rice bitstring made by :func:`encode_rice`."""
    _validate_k(k)
    return decode(bits, 1 << k, count=count)


def suggest_m(mean):
    """Suggest a Golomb parameter for data with the given mean.

    For a geometric distribution the optimal ``m`` is roughly
    ``0.69 * mean``; the result is clamped to at least 1.
    """
    if isinstance(mean, bool) or not isinstance(mean, (int, float)):
        raise ValueError(f"mean must be a number, got {mean!r}")
    if mean != mean or mean in (float("inf"), float("-inf")):
        raise ValueError(f"mean must be finite, got {mean!r}")
    if mean < 0:
        raise ValueError(f"mean must be non-negative, got {mean!r}")
    return max(1, round(0.6931471805599453 * mean))
