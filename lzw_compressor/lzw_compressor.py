"""LZW compression for bytes.

Lempel-Ziv-Welch builds a dictionary of byte strings seen so far,
starting from the 256 single bytes.  The encoder greedily emits the
code for the longest known string and then adds that string plus the
next byte as a new dictionary entry, so repeated patterns collapse
into single codes.  The decoder rebuilds the identical dictionary
from the code stream alone (including the classic KwKwK case, where
a code refers to the entry the decoder is about to create).

Codes are packed into bytes with a variable width that grows as the
dictionary grows (9 bits at first), preceded by a 4-byte big-endian
code count so the decoder knows exactly how many codes to read.
Standard library only.
"""

from __future__ import annotations

FIRST_FREE_CODE = 256
DEFAULT_MAX_DICT_SIZE = 65536
_HEADER_BYTES = 4


def _check_bytes(data, name="data"):
    if isinstance(data, (bytearray, memoryview)):
        return bytes(data)
    if not isinstance(data, bytes):
        raise TypeError(f"{name} must be bytes, got {type(data).__name__}")
    return data


def _check_max_dict_size(max_dict_size):
    if isinstance(max_dict_size, bool) or not isinstance(max_dict_size, int):
        raise TypeError("max_dict_size must be an int")
    if max_dict_size < FIRST_FREE_CODE:
        raise ValueError(
            f"max_dict_size must be at least {FIRST_FREE_CODE}, "
            f"got {max_dict_size}")
    return max_dict_size


def lzw_encode(data, max_dict_size=DEFAULT_MAX_DICT_SIZE):
    """Encode bytes to a list of LZW codes (ints >= 0)."""
    data = _check_bytes(data)
    max_dict_size = _check_max_dict_size(max_dict_size)
    if not data:
        return []
    dictionary = {bytes([i]): i for i in range(256)}
    next_code = FIRST_FREE_CODE
    codes = []
    current = data[:1]
    for byte in data[1:]:
        extended = current + bytes([byte])
        if extended in dictionary:
            current = extended
            continue
        codes.append(dictionary[current])
        if next_code < max_dict_size:
            dictionary[extended] = next_code
            next_code += 1
        current = bytes([byte])
    codes.append(dictionary[current])
    return codes


def _check_codes(codes):
    if isinstance(codes, (str, bytes, bytearray)) or \
            not hasattr(codes, "__iter__"):
        raise TypeError("codes must be an iterable of ints")
    codes = list(codes)
    for code in codes:
        if isinstance(code, bool) or not isinstance(code, int):
            raise TypeError(f"each code must be an int, got {code!r}")
        if code < 0:
            raise ValueError(f"codes must be non-negative, got {code}")
    return codes


def lzw_decode(codes, max_dict_size=DEFAULT_MAX_DICT_SIZE):
    """Decode a list of LZW codes back to the original bytes."""
    codes = _check_codes(codes)
    max_dict_size = _check_max_dict_size(max_dict_size)
    if not codes:
        return b""
    if codes[0] > 255:
        raise ValueError(
            f"first code must be a single byte (0-255), got {codes[0]}")
    dictionary = {i: bytes([i]) for i in range(256)}
    next_code = FIRST_FREE_CODE
    previous = dictionary[codes[0]]
    out = bytearray(previous)
    for code in codes[1:]:
        if code in dictionary:
            entry = dictionary[code]
        elif code == next_code and next_code < max_dict_size:
            # KwKwK: the code is the entry we are about to create.
            entry = previous + previous[:1]
        else:
            raise ValueError(
                f"invalid code {code}: dictionary next free code "
                f"is {next_code}")
        out += entry
        if next_code < max_dict_size:
            dictionary[next_code] = previous + entry[:1]
            next_code += 1
        previous = entry
    return bytes(out)


def _code_width(next_code):
    """Bits needed for a code when the decoder's next free code is given.

    A code may equal ``next_code`` (KwKwK), so the width must be able
    to represent that value, with a 9-bit floor.
    """
    return max(9, next_code.bit_length())


def pack_codes(codes, max_dict_size=DEFAULT_MAX_DICT_SIZE):
    """Pack codes into bytes: 4-byte count header + variable-width codes."""
    codes = _check_codes(codes)
    max_dict_size = _check_max_dict_size(max_dict_size)
    out = bytearray(len(codes).to_bytes(_HEADER_BYTES, "big"))
    next_code = FIRST_FREE_CODE
    accumulator = 0
    accumulator_bits = 0
    for index, code in enumerate(codes):
        width = _code_width(next_code)
        if code >= (1 << width):
            raise ValueError(
                f"code {code} at position {index} does not fit in "
                f"{width} bits for this dictionary state")
        accumulator = (accumulator << width) | code
        accumulator_bits += width
        while accumulator_bits >= 8:
            accumulator_bits -= 8
            out.append((accumulator >> accumulator_bits) & 0xFF)
        accumulator &= (1 << accumulator_bits) - 1
        # Mirror the decoder: it adds an entry after every code but
        # the first, until the dictionary is full.
        if index >= 1 and next_code < max_dict_size:
            next_code += 1
    if accumulator_bits:
        out.append((accumulator << (8 - accumulator_bits)) & 0xFF)
    return bytes(out)


def unpack_codes(packed, max_dict_size=DEFAULT_MAX_DICT_SIZE):
    """Unpack bytes produced by :func:`pack_codes` back to a code list."""
    packed = _check_bytes(packed, "packed")
    max_dict_size = _check_max_dict_size(max_dict_size)
    if len(packed) < _HEADER_BYTES:
        raise ValueError(
            f"packed data too short: need {_HEADER_BYTES}-byte header, "
            f"got {len(packed)} bytes")
    count = int.from_bytes(packed[:_HEADER_BYTES], "big")
    body = packed[_HEADER_BYTES:]
    codes = []
    next_code = FIRST_FREE_CODE
    bit_position = 0
    total_bits = len(body) * 8
    for index in range(count):
        width = _code_width(next_code)
        if bit_position + width > total_bits:
            raise ValueError(
                f"packed data truncated at code {index} of {count}")
        value = 0
        for _ in range(width):
            byte = body[bit_position // 8]
            bit = (byte >> (7 - bit_position % 8)) & 1
            value = (value << 1) | bit
            bit_position += 1
        codes.append(value)
        if index >= 1 and next_code < max_dict_size:
            next_code += 1
    return codes


def compress(data, max_dict_size=DEFAULT_MAX_DICT_SIZE):
    """Compress bytes to packed LZW bytes."""
    return pack_codes(lzw_encode(data, max_dict_size), max_dict_size)


def decompress(packed, max_dict_size=DEFAULT_MAX_DICT_SIZE):
    """Decompress bytes produced by :func:`compress`."""
    return lzw_decode(unpack_codes(packed, max_dict_size), max_dict_size)


def compression_ratio(original, compressed):
    """Return len(compressed) / len(original); < 1 means it shrank."""
    original = _check_bytes(original, "original")
    compressed = _check_bytes(compressed, "compressed")
    if not original:
        raise ValueError("original must be non-empty to compute a ratio")
    return len(compressed) / len(original)
