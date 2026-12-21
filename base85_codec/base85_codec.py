"""Base85 encoding/decoding, from scratch.

Variant: the RFC 1924 / Python ``base64.b85encode`` alphabet
(``0-9 A-Z a-z !#$%&()*+-;<=>?@^_`{|}~``), *not* Adobe ascii85
(which starts at ``!`` and has ``z`` compression).  Every 4 input
bytes are read as a big-endian 32-bit integer and written as 5
base-85 digits, most significant first -- 25% overhead instead of
base64's 33%.

A final partial group of ``n`` bytes (1..3) is zero-padded to 4
bytes, encoded, and truncated to ``n + 1`` characters; decoding
pads the group back out with the largest digit (``~``) and keeps
the first ``n`` bytes.  There is no ``=`` padding character, so the
encoded length alone determines the decoded length -- and a length
of ``1 mod 5`` is impossible and rejected.
"""

from __future__ import annotations

__all__ = ["ALPHABET", "encode", "decode", "encode_base85", "decode_base85"]

ALPHABET = ("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "abcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~")
_VALUES = {ch: i for i, ch in enumerate(ALPHABET)}
_MAX_VALUE = 0xFFFFFFFF


def _as_bytes(data, what="data"):
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"{what} must be bytes-like, got {type(data).__name__}")
    return data


def encode(data):
    """Encode *data* (bytes) to a base85 ``str``."""
    data = _as_bytes(data)
    out = []
    for start in range(0, len(data), 4):
        chunk = data[start:start + 4]
        value = int.from_bytes(chunk.ljust(4, b"\x00"), "big")
        digits = []
        for _ in range(5):
            value, rem = divmod(value, 85)
            digits.append(ALPHABET[rem])
        group = "".join(reversed(digits))
        out.append(group if len(chunk) == 4 else group[:len(chunk) + 1])
    return "".join(out)


def decode(text):
    """Decode a base85 ``str`` (or ASCII bytes) back to bytes.

    Raises ``ValueError`` for characters outside the alphabet, an
    impossible length (1 mod 5), or a group whose value exceeds
    2**32 - 1 (possible because 85**5 > 2**32).
    """
    if isinstance(text, (bytes, bytearray, memoryview)):
        try:
            text = bytes(text).decode("ascii")
        except UnicodeDecodeError:
            raise ValueError("encoded data must be ASCII") from None
    if not isinstance(text, str):
        raise ValueError(f"text must be str or bytes, got {type(text).__name__}")
    if len(text) % 5 == 1:
        raise ValueError(
            f"invalid base85 length {len(text)}: length mod 5 must not be 1")
    for pos, ch in enumerate(text):
        if ch not in _VALUES:
            raise ValueError(f"invalid base85 character {ch!r} at position {pos}")
    out = bytearray()
    for start in range(0, len(text), 5):
        group = text[start:start + 5]
        padded = group.ljust(5, ALPHABET[-1])  # pad with max digit '~'
        value = 0
        for ch in padded:
            value = value * 85 + _VALUES[ch]
        if value > _MAX_VALUE:
            raise ValueError(
                f"base85 group {group!r} at position {start} exceeds 32 bits")
        chunk = value.to_bytes(4, "big")
        out += chunk if len(group) == 5 else chunk[:len(group) - 1]
    return bytes(out)


encode_base85 = encode
decode_base85 = decode
