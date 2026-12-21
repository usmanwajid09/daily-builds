"""Tests for base58_codec (Bitcoin alphabet, known vectors)."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from base58_codec.base58_codec import ALPHABET, decode, encode


def test_empty():
    assert encode(b"") == ""
    assert decode("") == b""


def test_known_vector_hello_world():
    assert encode(b"hello world") == "StV1DL6CwTryKyV"
    assert decode("StV1DL6CwTryKyV") == b"hello world"


def test_known_vectors():
    assert encode(b"Hello World!") == "2NEpo7TZRRrLZSi2U"
    assert encode(b"a") == "2g"
    assert encode(b"abc") == "ZiCa"
    assert decode("ZiCa") == b"abc"


def test_leading_zero_bytes_become_ones():
    assert encode(b"\x00") == "1"
    assert encode(b"\x00\x00\x00") == "111"
    assert encode(b"\x00\x00hello") == "11Cn8eVZg"
    assert decode("111") == b"\x00\x00\x00"
    assert decode("11Cn8eVZg") == b"\x00\x00hello"


def test_alphabet_excludes_ambiguous_chars():
    assert len(ALPHABET) == 58
    for ch in "0OIl":
        assert ch not in ALPHABET


def test_roundtrip_all_byte_values():
    data = bytes(range(256))
    assert decode(encode(data)) == data


def test_roundtrip_random():
    rng = random.Random(5)
    for n in (1, 2, 10, 32, 100, 500):
        data = bytes(rng.randrange(256) for _ in range(n))
        assert decode(encode(data)) == data


def test_roundtrip_leading_zeros_random():
    rng = random.Random(6)
    for zeros in range(0, 6):
        data = b"\x00" * zeros + bytes(rng.randrange(1, 256) for _ in range(20))
        encoded = encode(data)
        assert encoded.startswith("1" * zeros)
        assert decode(encoded) == data


def test_encoded_output_uses_only_alphabet():
    rng = random.Random(7)
    data = bytes(rng.randrange(256) for _ in range(1000))
    assert set(encode(data)) <= set(ALPHABET)


def test_decode_accepts_bytes_input():
    assert decode(b"StV1DL6CwTryKyV") == b"hello world"
    assert encode(bytearray(b"abc")) == "ZiCa"


def test_ambiguous_characters_rejected():
    for bad in ("0", "O", "I", "l", "StV1DL6CwTryKy0"):
        with pytest.raises(ValueError):
            decode(bad)


def test_other_invalid_characters_rejected():
    for bad in ("hello world", "abc+def", "abc/def", "é"):
        with pytest.raises(ValueError):
            decode(bad)


def test_wrong_types_rejected():
    with pytest.raises(ValueError):
        encode("hello")
    with pytest.raises(ValueError):
        decode(58)


def test_single_byte_values():
    # Byte value v (< 58) encodes as the single digit ALPHABET[v].
    for v in (1, 57):
        assert encode(bytes([v])) == ALPHABET[v]
    assert encode(bytes([58])) == "21"  # 1*58 + 0
