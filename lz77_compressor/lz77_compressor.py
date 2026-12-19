"""LZ77 dictionary compression: compress/decompress round-trip.

The encoder slides a window over the input and emits tokens
``(offset, length, next_byte)``: copy ``length`` bytes from ``offset``
bytes back in the already-decoded output (overlapping copies allowed,
which encodes runs), then emit the literal ``next_byte``.  A token
with ``offset == length == 0`` is a pure literal.  The final token's
``next_byte`` may be ``None`` when the input ends inside a match.
This is the scheme behind DEFLATE/gzip, minus Huffman coding.
"""

DEFAULT_WINDOW = 4096
DEFAULT_LOOKAHEAD = 18


def _validate_params(window_size, lookahead):
    for name, value in (("window_size", window_size), ("lookahead", lookahead)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_data(data, name="data"):
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(
            f"{name} must be bytes (encode text first), got {type(data).__name__}")
    return data


def compress(data, window_size=DEFAULT_WINDOW, lookahead=DEFAULT_LOOKAHEAD):
    """Compress ``data`` (bytes) to a list of ``(offset, length, next)`` tokens."""
    data = _validate_data(data)
    _validate_params(window_size, lookahead)
    tokens = []
    i, n = 0, len(data)
    while i < n:
        best_offset, best_length = 0, 0
        start = max(0, i - window_size)
        # Longest match wins; on ties the nearest (largest start) is kept
        # because we scan backwards and only replace on strictly longer.
        for j in range(i - 1, start - 1, -1):
            length = 0
            while (length < lookahead and i + length < n
                   and data[j + length] == data[i + length]):
                length += 1
            if length > best_length:
                best_offset, best_length = i - j, length
                if best_length == lookahead:
                    break
        if best_length == 0:
            tokens.append((0, 0, data[i]))
            i += 1
        else:
            end = i + best_length
            next_byte = data[end] if end < n else None
            tokens.append((best_offset, best_length, next_byte))
            i = end + (1 if next_byte is not None else 0)
    return tokens


def decompress(tokens):
    """Rebuild the original bytes from ``compress`` tokens, with validation."""
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, (list, tuple)):
        raise ValueError("tokens must be a list or tuple of (offset, length, next) tuples")
    out = bytearray()
    for index, token in enumerate(tokens):
        if not isinstance(token, (list, tuple)) or len(token) != 3:
            raise ValueError(f"token {index} must be a 3-tuple, got {token!r}")
        offset, length, next_byte = token
        for name, value in (("offset", offset), ("length", length)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(
                    f"token {index}: {name} must be a non-negative integer, "
                    f"got {value!r}")
        if offset == 0 and length != 0:
            raise ValueError(f"token {index}: length must be 0 when offset is 0")
        if length > 0 and not 1 <= offset <= len(out):
            raise ValueError(
                f"token {index}: offset {offset} outside the {len(out)} "
                f"bytes decoded so far")
        if next_byte is not None and (
                not isinstance(next_byte, int) or isinstance(next_byte, bool)
                or not 0 <= next_byte <= 255):
            raise ValueError(
                f"token {index}: next_byte must be None or an int in "
                f"0..255, got {next_byte!r}")
        if next_byte is None and index != len(tokens) - 1:
            raise ValueError(f"token {index}: next_byte None only allowed last")
        for _ in range(length):  # byte-by-byte so overlapping copies work
            out.append(out[-offset])
        if next_byte is not None:
            out.append(next_byte)
    return bytes(out)


def compress_text(text, window_size=DEFAULT_WINDOW, lookahead=DEFAULT_LOOKAHEAD):
    """Compress a string (UTF-8) to LZ77 tokens."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    return compress(text.encode("utf-8"), window_size, lookahead)


def decompress_text(tokens):
    """Decompress tokens back to a string (UTF-8)."""
    return decompress(tokens).decode("utf-8")


def analyze(data, window_size=DEFAULT_WINDOW, lookahead=DEFAULT_LOOKAHEAD):
    """Token count and estimated size vs. the original.

    Size estimate packs each token into 3 bytes (12-bit offset,
    4-bit length, 8-bit literal) -- the classic LZ77 teaching layout.
    """
    data = _validate_data(data)
    tokens = compress(data, window_size, lookahead)
    estimated = 3 * len(tokens)
    return {
        "original_size": len(data),
        "token_count": len(tokens),
        "estimated_size": estimated,
        "compression_ratio": (estimated / len(data)) if data else 0.0,
        "round_trip_ok": decompress(tokens) == data,
        "tokens": tokens,
    }
