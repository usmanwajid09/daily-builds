"""Tests for base32_codec (RFC 4648 vectors, base64.b32encode oracle)."""

import base64
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from base32_codec.base32_codec import decode, encode

RFC4648 = [
    (b"", ""),
    (b"f", "MY======"),
    (b"fo", "MZXQ===="),
    (b"foo", "MZXW6==="),
    (b"foob", "MZXW6YQ="),
    (b"fooba", "MZXW6YTB"),
    (b"foobar", "MZXW6YTBOI======"),
]


def test_rfc4648_encode_vectors():
    for data, expected in RFC4648:
        assert encode(data) == expected


def test_rfc4648_decode_vectors():
    for expected, text in RFC4648:
        assert decode(text) == expected


def test_known_vector_hello_world():
    assert encode(b"hello world") == "NBSWY3DPEB3W64TMMQ======"
    assert decode("NBSWY3DPEB3W64TMMQ======") == b"hello world"


def test_matches_stdlib_oracle_all_lengths():
    rng = random.Random(3)
    for n in range(0, 65):
        data = bytes(rng.randrange(256) for _ in range(n))
        assert encode(data).encode("ascii") == base64.b32encode(data)
        assert decode(base64.b32encode(data)) == data


def test_roundtrip_all_byte_values():
    data = bytes(range(256))
    assert decode(encode(data)) == data


def test_roundtrip_random():
    rng = random.Random(9)
    for n in (1, 4, 5, 6, 100, 999):
        data = bytes(rng.randrange(256) for _ in range(n))
        assert decode(encode(data)) == data


def test_padding_counts_by_leftover():
    pads = {n: len(encode(b"x" * n)) - len(encode(b"x" * n).rstrip("="))
            for n in range(1, 6)}
    assert pads == {1: 6, 2: 4, 3: 3, 4: 1, 5: 0}


def test_encoded_length_multiple_of_eight():
    for n in range(0, 30):
        assert len(encode(b"x" * n)) % 8 == 0


def test_decode_accepts_bytes_input():
    assert decode(b"MZXW6YTBOI======") == b"foobar"
    assert encode(bytearray(b"foo")) == "MZXW6==="


def test_invalid_length_rejected():
    for bad in ("MY", "MZXW6YT", "MZXW6YTBOI====="):
        with pytest.raises(ValueError):
            decode(bad)


def test_illegal_pad_counts_rejected():
    for bad in ("MZXW6Y==", "MZX=====", "MZ======"[:-1] + "A",
                "M=======", "MY=====", "MZXW6YTB========"):
        with pytest.raises(ValueError):
            decode(bad)


def test_padding_in_middle_rejected():
    for bad in ("MY======MY======", "MZXW6==AMZXW6YTB", "=ZXW6YTB"):
        with pytest.raises(ValueError):
            decode(bad)


def test_invalid_characters_rejected():
    # '1', '8', '9', '0' are not in A-Z2-7; lowercase is not accepted.
    for bad in ("MZXW6YT1", "MZXW6YT8", "mzxw6ytb", "MZXW6YT!"):
        with pytest.raises(ValueError):
            decode(bad)


def test_wrong_types_rejected():
    with pytest.raises(ValueError):
        encode("foobar")
    with pytest.raises(ValueError):
        decode(32)
