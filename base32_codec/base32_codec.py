"""RFC 4648 base32 encoding/decoding, from scratch.

Alphabet ``A-Z2-7`` with ``=`` padding.  Every 5 input bytes (40
bits) become 8 characters of 5 bits each.  A final partial group is
zero-padded on the right and the unused characters replaced by
padding, giving the only legal (data chars, pad chars) pairs per
8-character block: (8,0), (2,6), (4,4), (5,3) and (7,1) for 5, 1, 2,
3 and 4 leftover bytes respectively.  The decoder enforces exactly
that, so bad padding is an error rather than silently accepted.
"""

from __future__ import annotations

__all__ = ["ALPHABET", "encode", "decode", "encode_base32", "decode_base32"]

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
_VALUES = {ch: i for i, ch in enumerate(ALPHABET)}
# leftover bytes -> (data chars, pad chars) in the final block
_PARTIAL = {1: (2, 6), 2: (4, 4), 3: (5, 3), 4: (7, 1)}
_LEGAL_PADS = {0, 1, 3, 4, 6}


def encode(data):
    """Encode *data* (bytes) to an RFC 4648 base32 ``str`` with padding."""
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    out = []
    for start in range(0, len(data), 5):
        chunk = data[start:start + 5]
        value = int.from_bytes(chunk.ljust(5, b"\x00"), "big")
        chars = [ALPHABET[(value >> shift) & 0x1F]
                 for shift in (35, 30, 25, 20, 15, 10, 5, 0)]
        if len(chunk) < 5:
            data_chars, pad_chars = _PARTIAL[len(chunk)]
            chars = chars[:data_chars] + ["="] * pad_chars
        out.append("".join(chars))
    return "".join(out)


def decode(text):
    """Decode an RFC 4648 base32 ``str`` (or ASCII bytes) to bytes.

    Raises ``ValueError`` for a length that is not a multiple of 8,
    characters outside ``A-Z2-7`` (lowercase included), padding
    anywhere but a single trailing run, or an illegal pad count.
    """
    if isinstance(text, (bytes, bytearray, memoryview)):
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise ValueError("encoded data must be ASCII") from None
    if not isinstance(text, str):
        raise ValueError(f"text must be str or bytes, got {type(text).__name__}")
    if len(text) % 8 != 0:
        raise ValueError(
            f"invalid base32 length {len(text)}: must be a multiple of 8")
    pad = len(text) - len(text.rstrip("="))
    if pad not in _LEGAL_PADS:
        raise ValueError(
            f"invalid base32 padding: {pad} pad character(s); "
            f"legal counts are 0, 1, 3, 4, 6")
    body = text[:len(text) - pad] if pad else text
    if "=" in body:
        raise ValueError("base32 padding may only appear at the end")
    for pos, ch in enumerate(body):
        if ch not in _VALUES:
            raise ValueError(f"invalid base32 character {ch!r} at position {pos}")
    out = bytearray()
    for start in range(0, len(text), 8):
        block = text[start:start + 8]
        block_pad = block.count("=")
        if block_pad and start + 8 != len(text):
            raise ValueError("base32 padding may only appear in the final block")
        value = 0
        for ch in block.rstrip("="):
            value = (value << 5) | _VALUES[ch]
        value <<= 5 * block_pad  # restore the zero bits padding replaced
        chunk = value.to_bytes(5, "big")
        keep = 5 - {0: 0, 1: 1, 3: 2, 4: 3, 6: 4}[block_pad]
        out += chunk[:keep]
    return bytes(out)


encode_base32 = encode
decode_base32 = decode
