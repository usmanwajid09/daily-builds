"""Base58 encoding/decoding, from scratch (Bitcoin alphabet).

The alphabet ``123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz``
omits the visually ambiguous ``0``, ``O``, ``I`` and ``l``.  The whole
byte string is treated as one big-endian integer and repeatedly
divided by 58; there is no padding and no fixed group size, so the
encoded length varies with the value.  Leading zero bytes would be
lost in that conversion, so each one is preserved explicitly as a
leading ``'1'`` (the digit for zero) -- the convention Bitcoin uses
for addresses.
"""

from __future__ import annotations

__all__ = ["ALPHABET", "encode", "decode", "encode_base58", "decode_base58"]

ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_VALUES = {ch: i for i, ch in enumerate(ALPHABET)}


def encode(data):
    """Encode *data* (bytes) to a base58 ``str``."""
    if isinstance(data, (bytearray, memoryview)):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    if not data:
        return ""
    leading_zeros = len(data) - len(data.lstrip(b"\x00"))
    value = int.from_bytes(data, "big")
    digits = []
    while value > 0:
        value, rem = divmod(value, 58)
        digits.append(ALPHABET[rem])
    return ALPHABET[0] * leading_zeros + "".join(reversed(digits))


def decode(text):
    """Decode a base58 ``str`` (or ASCII bytes) back to bytes.

    Raises ``ValueError`` for any character outside the alphabet
    (including the excluded ``0``, ``O``, ``I``, ``l``).
    """
    if isinstance(text, (bytes, bytearray, memoryview)):
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise ValueError("encoded data must be ASCII") from None
    if not isinstance(text, str):
        raise ValueError(f"text must be str or bytes, got {type(text).__name__}")
    if not text:
        return b""
    for pos, ch in enumerate(text):
        if ch not in _VALUES:
            raise ValueError(f"invalid base58 character {ch!r} at position {pos}")
    leading_ones = len(text) - len(text.lstrip(ALPHABET[0]))
    value = 0
    for ch in text:
        value = value * 58 + _VALUES[ch]
    body = value.to_bytes((value.bit_length() + 7) // 8, "big") if value else b""
    return b"\x00" * leading_ones + body


encode_base58 = encode
decode_base58 = decode
