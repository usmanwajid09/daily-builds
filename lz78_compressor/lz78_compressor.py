"""LZ78 dictionary compression for bytes.

LZ78 (Ziv & Lempel, 1978) parses the input into the longest phrases
already in a growing dictionary, emitting ``(dictionary_index,
next_byte)`` tokens.  Each token also adds ``phrase + next_byte`` to
the dictionary, so repeated substrings are later referenced by a
single index instead of being spelled out again.  Unlike LZ77 there
is no sliding window: the dictionary is the whole history, which
makes this a clean teaching implementation and a decent compressor
for repetitive data.

Tokens can be packed into bytes with :func:`compress`; the packed
form stores the token count, a fixed index width, then a bitstream
of ``index | has_byte flag | byte`` per token.
"""

from __future__ import annotations

import math
import struct

__all__ = ["encode_tokens", "decode_tokens", "compress", "decompress",
           "compression_stats"]

_HEADER = struct.Struct(">IB")  # token count, index width in bits


def _as_bytes(data, name="data"):
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    if not isinstance(data, bytes):
        raise ValueError(f"{name} must be bytes-like, got {type(data).__name__}")
    return data


def encode_tokens(data):
    """Encode *data* (bytes) as a list of ``(index, byte_or_None)`` tokens.

    ``index`` 0 means the empty phrase.  A final token may carry
    ``None`` when the input ends exactly on a known phrase.
    """
    data = _as_bytes(data)
    dictionary = {b"": 0}
    tokens = []
    phrase = b""
    for byte in data:
        candidate = phrase + bytes([byte])
        if candidate in dictionary:
            phrase = candidate
        else:
            tokens.append((dictionary[phrase], byte))
            dictionary[candidate] = len(dictionary)
            phrase = b""
    if phrase:
        tokens.append((dictionary[phrase], None))
    return tokens


def _validate_token(token, position, dictionary_size):
    if not isinstance(token, (tuple, list)) or len(token) != 2:
        raise ValueError(f"token {position} must be an (index, byte) pair")
    index, byte = token
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError(f"token {position} index must be an int")
    if not 0 <= index < dictionary_size:
        raise ValueError(
            f"token {position} index {index} out of range "
            f"(dictionary size {dictionary_size})")
    if byte is not None and (isinstance(byte, bool)
                             or not isinstance(byte, int)
                             or not 0 <= byte <= 255):
        raise ValueError(f"token {position} byte must be None or 0..255")
    return index, byte


def decode_tokens(tokens):
    """Decode tokens from :func:`encode_tokens` back to bytes."""
    if isinstance(tokens, (bytes, str)) or not hasattr(tokens, "__iter__"):
        raise ValueError("tokens must be an iterable of (index, byte) pairs")
    phrases = [b""]  # index 0 = empty phrase
    out = bytearray()
    for position, token in enumerate(tokens):
        index, byte = _validate_token(token, position, len(phrases))
        phrase = phrases[index]
        if byte is None:
            out += phrase
        else:
            new_phrase = phrase + bytes([byte])
            out += new_phrase
            phrases.append(new_phrase)
    return bytes(out)


def compress(data):
    """Compress *data* (bytes) to a packed ``bytes`` object."""
    data = _as_bytes(data)
    tokens = encode_tokens(data)
    max_index = max((index for index, _ in tokens), default=0)
    width = max(1, math.ceil(math.log2(max_index + 1))) if max_index else 1
    bits = []
    for index, byte in tokens:
        bits.append(format(index, f"0{width}b"))
        if byte is None:
            bits.append("0")
        else:
            bits.append("1")
            bits.append(format(byte, "08b"))
    bitstring = "".join(bits)
    bitstring += "0" * (-len(bitstring) % 8)
    payload = int(bitstring, 2).to_bytes(len(bitstring) // 8, "big") \
        if bitstring else b""
    return _HEADER.pack(len(tokens), width) + payload


def decompress(blob):
    """Decompress bytes produced by :func:`compress`."""
    blob = _as_bytes(blob, "blob")
    if len(blob) < _HEADER.size:
        raise ValueError("compressed data too short for header")
    count, width = _HEADER.unpack(blob[:_HEADER.size])
    if not 1 <= width <= 64:
        raise ValueError(f"invalid index width {width}")
    payload = blob[_HEADER.size:]
    bitstring = "".join(format(b, "08b") for b in payload)
    tokens = []
    pos = 0
    for i in range(count):
        if pos + width + 1 > len(bitstring):
            raise ValueError(f"truncated stream at token {i}")
        index = int(bitstring[pos:pos + width], 2)
        pos += width
        has_byte = bitstring[pos] == "1"
        pos += 1
        if has_byte:
            if pos + 8 > len(bitstring):
                raise ValueError(f"truncated stream at token {i} byte")
            byte = int(bitstring[pos:pos + 8], 2)
            pos += 8
        else:
            byte = None
        tokens.append((index, byte))
    return decode_tokens(tokens)


def compression_stats(data):
    """Return dict with sizes, token count, dictionary size and ratio."""
    data = _as_bytes(data)
    tokens = encode_tokens(data)
    packed = compress(data)
    return {
        "original_bytes": len(data),
        "compressed_bytes": len(packed),
        "tokens": len(tokens),
        "dictionary_phrases": 1 + sum(1 for _, b in tokens if b is not None),
        "ratio": (len(packed) / len(data)) if data else 0.0,
        "bits_per_byte": (8 * len(packed) / len(data)) if data else 0.0,
    }
