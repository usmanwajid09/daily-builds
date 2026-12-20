"""Elias gamma coding for positive integers.

A universal prefix code: to encode ``n >= 1``, write ``floor(log2 n)``
zero bits, then ``n`` in binary. Small values are very short
(1 -> ``1``, 2 -> ``010``, 4 -> ``00100``) and codewords can be
concatenated with no separators because the leading zeros announce
how many bits follow. Used for small integers in inverted indexes
and other compressed posting lists.
"""


def _validate_positive(value, name="value"):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"Elias gamma codes positive integers only, got {value}")
    return value


def _validate_bits(bits, name="bits"):
    if not isinstance(bits, str):
        raise ValueError(f"{name} must be a bit string, got {type(bits).__name__}")
    if any(c not in "01" for c in bits):
        raise ValueError(f"{name} must contain only '0' and '1', got {bits!r}")
    return bits


def _validate_sequence(values):
    if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)):
        raise ValueError("values must be a list or tuple of positive integers")
    return [_validate_positive(v, f"values[{i}]") for i, v in enumerate(values)]


def code_length(value):
    """Bits needed for ``value``: ``2*floor(log2 value) + 1``."""
    _validate_positive(value)
    return 2 * (value.bit_length() - 1) + 1


def encode(value):
    """Encode one positive int, e.g. ``encode(5) == '00101'``."""
    _validate_positive(value)
    binary = bin(value)[2:]
    return "0" * (len(binary) - 1) + binary


def decode_prefix(bits, offset=0):
    """Decode one codeword at ``offset``; return ``(value, next_offset)``."""
    _validate_bits(bits)
    if not isinstance(offset, int) or isinstance(offset, bool):
        raise ValueError(f"offset must be an integer, got {offset!r}")
    if not 0 <= offset < len(bits):
        raise ValueError(f"offset {offset} outside bit string of length {len(bits)}")
    zeros = 0
    pos = offset
    while pos < len(bits) and bits[pos] == "0":
        zeros += 1
        pos += 1
    if pos >= len(bits):
        raise ValueError("truncated codeword: leading zeros with no following 1")
    end = pos + zeros + 1
    if end > len(bits):
        raise ValueError(
            f"truncated codeword: {zeros} leading zeros promise "
            f"{zeros + 1} payload bits, only {len(bits) - pos} remain")
    return int(bits[pos:end], 2), end


def decode(bits):
    """Decode a bit string holding exactly one codeword."""
    _validate_bits(bits)
    if not bits:
        raise ValueError("bits must not be empty")
    value, pos = decode_prefix(bits, 0)
    if pos != len(bits):
        raise ValueError(f"{len(bits) - pos} trailing bit(s) after one codeword")
    return value


def encode_sequence(values):
    """Concatenate codewords for a sequence of positive ints."""
    return "".join(encode(v) for v in _validate_sequence(values))


def decode_sequence(bits):
    """Inverse of :func:`encode_sequence`; rejects truncated tails."""
    _validate_bits(bits)
    out, pos = [], 0
    while pos < len(bits):
        value, pos = decode_prefix(bits, pos)
        out.append(value)
    return out


def analyze(values):
    """Total bits vs. naive 32-bit storage, plus round-trip check."""
    values = _validate_sequence(values)
    bits = encode_sequence(values)
    naive = 32 * len(values)
    return {
        "count": len(values),
        "bits_used": len(bits),
        "naive_bits": naive,
        "compression_ratio": (len(bits) / naive) if naive else 0.0,
        "avg_bits_per_value": (len(bits) / len(values)) if values else 0.0,
        "round_trip_ok": decode_sequence(bits) == values,
        "bits": bits,
    }
