"""Run-length encoding (RLE) for strings and bytes.

RLE replaces each maximal run of one repeated value with a
``(value, count)`` pair: ``"aaabbb"`` becomes ``[("a", 3), ("b", 3)]``.
It compresses data with long runs (simple images, sparse bitmaps)
and expands alternating data, which ``analyze`` makes explicit.
``encode_to_bytes``/``decode_from_bytes`` give the packed form used
by formats like PackBits' simplest cousin: alternating count/value
bytes, with runs longer than 255 split into several pairs.
"""


def _validate_data(data, name="data"):
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, (str, bytes)):
        raise ValueError(
            f"{name} must be str or bytes, got {type(data).__name__}")
    return data


def encode(data):
    """Encode str/bytes to ``[(value, count), ...]`` pairs.

    Values are one-character strings for str input and ints (0-255)
    for bytes input.  Empty input encodes to ``[]``.
    """
    data = _validate_data(data)
    pairs = []
    for value in data:
        if pairs and pairs[-1][0] == value:
            pairs[-1] = (value, pairs[-1][1] + 1)
        else:
            pairs.append((value, 1))
    return pairs


def _validate_pairs(pairs):
    if isinstance(pairs, (str, bytes)) or not isinstance(pairs, (list, tuple)):
        raise ValueError("pairs must be a list or tuple of (value, count) tuples")
    kinds = set()
    for index, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"pair {index} must be a (value, count) tuple, got {pair!r}")
        value, count = pair
        if isinstance(value, str):
            if len(value) != 1:
                raise ValueError(
                    f"pair {index}: string values must be one character, got {value!r}")
            kinds.add("str")
        elif isinstance(value, int) and not isinstance(value, bool):
            if not 0 <= value <= 255:
                raise ValueError(f"pair {index}: byte value out of range: {value!r}")
            kinds.add("bytes")
        else:
            raise ValueError(
                f"pair {index}: value must be a character or byte int, got {value!r}")
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError(
                f"pair {index}: count must be a positive integer, got {count!r}")
    if len(kinds) > 1:
        raise ValueError("pairs must not mix string and byte values")
    return pairs


def decode(pairs, as_bytes=False):
    """Decode ``(value, count)`` pairs back to str (default) or bytes.

    The output type follows the values; ``as_bytes`` only decides the
    result for an empty pair list (``b""`` instead of ``""``).
    """
    pairs = _validate_pairs(pairs)
    if not pairs:
        return b"" if as_bytes else ""
    if isinstance(pairs[0][0], int):
        return bytes(value for value, count in pairs for _ in range(count))
    return "".join(value * count for value, count in pairs)


def encode_to_bytes(data):
    """Packed RLE for bytes: ``count, value, count, value, ...``.

    Runs longer than 255 are split into multiple pairs.
    """
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes, got {type(data).__name__}")
    out = bytearray()
    for value, count in encode(data):
        while count > 255:
            out += bytes((255, value))
            count -= 255
        out += bytes((count, value))
    return bytes(out)


def decode_from_bytes(packed):
    """Inverse of :func:`encode_to_bytes`."""
    if isinstance(packed, (bytearray, memoryview)):
        packed = bytes(packed)
    if not isinstance(packed, bytes):
        raise ValueError(f"packed must be bytes, got {type(packed).__name__}")
    if len(packed) % 2:
        raise ValueError(
            f"packed RLE must have even length (count/value pairs), "
            f"got {len(packed)} bytes")
    pairs = []
    for i in range(0, len(packed), 2):
        count, value = packed[i], packed[i + 1]
        if count == 0:
            raise ValueError(f"packed pair {i // 2}: count must be at least 1")
        pairs.append((value, count))
    return decode(pairs, as_bytes=True)


def analyze(data):
    """Run count and packed-size ratio for ``data`` (str measured as UTF-8)."""
    data = _validate_data(data)
    pairs = encode(data)
    original = len(data.encode("utf-8")) if isinstance(data, str) else len(data)
    packed = 2 * sum((count + 254) // 255 for _, count in pairs)
    return {
        "original_size": original,
        "run_count": len(pairs),
        "packed_size": packed,
        "compression_ratio": (packed / original) if original else 0.0,
        "round_trip_ok": decode(pairs, as_bytes=isinstance(data, bytes)) == data,
        "pairs": pairs,
    }
