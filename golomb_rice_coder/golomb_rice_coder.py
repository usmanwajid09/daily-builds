"""Golomb and Rice coding for non-negative integers.

Golomb codes are optimal for geometrically distributed values
(small values common, large values rare — e.g. gaps between events,
prediction residuals, run lengths).  A value ``n`` with parameter
``m`` is split into quotient ``q = n // m`` written in unary and
remainder ``r = n % m`` written in truncated binary.  Rice coding
is the special case ``m = 2**k``, where the remainder is just the
low ``k`` bits — the form used in FLAC, JPEG-LS and many codecs.

Sequences are packed into bytes; decoding needs the value count
(the bitstream itself carries no terminator).
"""

from __future__ import annotations

import math

__all__ = ["encode_value", "decode_value", "rice_encode", "rice_decode",
           "encode_values", "decode_values", "optimal_k", "optimal_m",
           "average_bits"]

_MAX_K = 31
_MAX_M = 1 << 31


def _check_value(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"value must be an int, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"value must be non-negative, got {n}")
    return n


def _check_m(m):
    if isinstance(m, bool) or not isinstance(m, int) or not 1 <= m <= _MAX_M:
        raise ValueError(f"m must be an int in 1..{_MAX_M}, got {m!r}")
    return m


def _check_k(k):
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= _MAX_K:
        raise ValueError(f"k must be an int in 0..{_MAX_K}, got {k!r}")
    return k


def _check_values(values):
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise ValueError("values must be an iterable of non-negative ints")
    return [_check_value(v) for v in values]


def encode_value(n, m):
    """Golomb-encode one value with parameter *m*; returns a bitstring."""
    _check_value(n)
    _check_m(m)
    q, r = divmod(n, m)
    bits = "1" * q + "0"
    if m == 1:
        return bits
    b = math.ceil(math.log2(m))          # remainder bits (truncated binary)
    cutoff = (1 << b) - m                # first `cutoff` remainders use b-1 bits
    if r < cutoff:
        bits += format(r, f"0{b - 1}b") if b > 1 else ""
    else:
        bits += format(r + cutoff, f"0{b}b")
    return bits


def decode_value(bits, m, pos=0):
    """Decode one Golomb value from *bits* at *pos*; return (value, next_pos)."""
    _check_m(m)
    if not isinstance(bits, str) or set(bits) - {"0", "1"}:
        raise ValueError("bits must be a string of '0' and '1'")
    if isinstance(pos, bool) or not isinstance(pos, int) or not 0 <= pos <= len(bits):
        raise ValueError("pos must be an int within the bitstring")
    q = 0
    while pos < len(bits) and bits[pos] == "1":
        q += 1
        pos += 1
    if pos >= len(bits):
        raise ValueError("truncated unary quotient")
    pos += 1  # terminating 0
    if m == 1:
        return q, pos
    b = math.ceil(math.log2(m))
    cutoff = (1 << b) - m
    if cutoff == 0:
        # m is a power of two: remainder is exactly b bits.
        if pos + b > len(bits):
            raise ValueError("truncated remainder")
        r = int(bits[pos:pos + b], 2) if b else 0
        return q * m + r, pos + b
    if pos + b - 1 > len(bits):
        raise ValueError("truncated remainder")
    head = int(bits[pos:pos + b - 1], 2) if b > 1 else 0
    if head < cutoff:
        return q * m + head, pos + b - 1
    if pos + b > len(bits):
        raise ValueError("truncated remainder")
    r = int(bits[pos:pos + b], 2) - cutoff
    return q * m + r, pos + b


def rice_encode(n, k):
    """Rice-encode one value (Golomb with ``m = 2**k``) to a bitstring."""
    _check_k(k)
    return encode_value(n, 1 << k)


def rice_decode(bits, k, pos=0):
    """Decode one Rice value from *bits* at *pos*; return (value, next_pos)."""
    _check_k(k)
    return decode_value(bits, 1 << k, pos)


def encode_values(values, k=None, m=None):
    """Pack a sequence of non-negative ints into bytes.

    Give exactly one of ``k`` (Rice) or ``m`` (Golomb); with neither,
    the optimal Rice ``k`` for the data is chosen.  Returns
    ``(packed_bytes, parameter_used)`` where the parameter is ``k``
    if Rice was used/selected, else ``m``.
    """
    values = _check_values(values)
    if k is not None and m is not None:
        raise ValueError("give only one of k (Rice) and m (Golomb)")
    if m is not None:
        _check_m(m)
        bits = "".join(encode_value(v, m) for v in values)
        parameter = m
    else:
        if k is None:
            k = optimal_k(values) if values else 0
        _check_k(k)
        bits = "".join(rice_encode(v, k) for v in values)
        parameter = k
    padded = bits + "0" * (-len(bits) % 8)
    packed = int(padded, 2).to_bytes(len(padded) // 8, "big") if padded else b""
    return packed, parameter


def decode_values(packed, count, k=None, m=None):
    """Unpack *count* values packed by :func:`encode_values`.

    Give the same ``k`` or ``m`` used for encoding.
    """
    if isinstance(packed, (bytearray, memoryview)):
        packed = bytes(packed)
    if not isinstance(packed, bytes):
        raise ValueError("packed must be bytes-like")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative int")
    if (k is None) == (m is None):
        raise ValueError("give exactly one of k (Rice) and m (Golomb)")
    bits = "".join(format(b, "08b") for b in packed)
    values, pos = [], 0
    for _ in range(count):
        if m is not None:
            value, pos = decode_value(bits, m, pos)
        else:
            value, pos = rice_decode(bits, k, pos)
        values.append(value)
    return values


def optimal_k(values):
    """Rice parameter minimising total bits for *values*."""
    values = _check_values(values)
    if not values:
        raise ValueError("cannot choose k for empty values")
    best_k, best_bits = 0, None
    for k in range(0, _MAX_K + 1):
        total = sum(v >> k for v in values) + len(values) * (1 + k)
        if best_bits is None or total < best_bits:
            best_k, best_bits = k, total
        if k > 0 and all(v >> k == 0 for v in values):
            break
    return best_k


def optimal_m(values):
    """Golomb parameter near-optimal for *values* (from the mean).

    For a geometric distribution with mean ``mu`` the optimal ``m``
    satisfies ``m ~= mu * ln 2``; the few candidates around that are
    scored exactly and the best returned.
    """
    values = _check_values(values)
    if not values:
        raise ValueError("cannot choose m for empty values")
    mean = sum(values) / len(values)
    guess = max(1, round(mean * math.log(2)))
    candidates = range(max(1, guess - 3), guess + 4)
    return min(candidates,
               key=lambda m: sum(len(encode_value(v, m)) for v in values))


def average_bits(values, k=None, m=None):
    """Mean code length (bits/value) for the given parameter."""
    values = _check_values(values)
    if not values:
        raise ValueError("values must not be empty")
    if (k is None) == (m is None):
        raise ValueError("give exactly one of k (Rice) and m (Golomb)")
    if m is not None:
        total = sum(len(encode_value(v, m)) for v in values)
    else:
        total = sum(len(rice_encode(v, k)) for v in values)
    return total / len(values)
