"""Fibonacci (Zeckendorf) coding for positive integers.

Every positive integer is a unique sum of non-consecutive Fibonacci
numbers ``1, 2, 3, 5, 8, ...`` (Zeckendorf representation). Writing
the indicator bits least-significant first and appending an extra
``1`` gives a codeword that ends in ``11`` and contains no other
``11`` -- so concatenated codewords are self-delimiting, and a
single flipped bit cannot silently desynchronise a whole stream the
way it can with Elias gamma.
"""


def _validate_positive(value, name="value"):
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"Fibonacci coding codes positive integers only, got {value}")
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


def _fib_weights_up_to(value):
    """Fibonacci weights 1, 2, 3, 5, ... not exceeding ``value``."""
    weights, a, b = [], 1, 2
    while a <= value:
        weights.append(a)
        a, b = b, a + b
    return weights


def zeckendorf(value):
    """Weights summing to ``value``, largest first, none consecutive.

    ``zeckendorf(10) == [8, 2]``.
    """
    _validate_positive(value)
    out, remaining = [], value
    for weight in reversed(_fib_weights_up_to(value)):
        if weight <= remaining:
            out.append(weight)
            remaining -= weight
    return out


def encode(value):
    """Encode one positive int, e.g. ``encode(4) == '1011'``."""
    _validate_positive(value)
    weights = _fib_weights_up_to(value)
    chosen = set(zeckendorf(value))
    bits = "".join("1" if w in chosen else "0" for w in weights)
    return bits + "1"  # terminator: makes the codeword end in '11'


def decode_prefix(bits, offset=0):
    """Decode one codeword at ``offset``; return ``(value, next_offset)``."""
    _validate_bits(bits)
    if not isinstance(offset, int) or isinstance(offset, bool):
        raise ValueError(f"offset must be an integer, got {offset!r}")
    if not 0 <= offset < len(bits):
        raise ValueError(f"offset {offset} outside bit string of length {len(bits)}")
    end = bits.find("11", offset)
    if end == -1:
        raise ValueError("truncated codeword: no terminating '11' found")
    payload = bits[offset:end + 1]  # drop the extra terminator bit
    weights, a, b = [], 1, 2
    for _ in payload:
        weights.append(a)
        a, b = b, a + b
    return sum(w for w, bit in zip(weights, payload) if bit == "1"), end + 2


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
