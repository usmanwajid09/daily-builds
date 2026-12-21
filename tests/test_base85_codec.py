"""Tests for base85_codec (stdlib base64.b85encode as oracle)."""

import base64
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from base85_codec.base85_codec import ALPHABET, decode, encode


def test_empty():
    assert encode(b"") == ""
    assert decode("") == b""


def test_known_vectors():
    assert encode(b"f") == "W&"
    assert encode(b"fo") == "W^V"
    assert encode(b"foo") == "W^Zo"
    assert encode(b"foob") == "W^Zp|"
    assert encode(b"foobar") == "W^Zp|VR8"
    assert encode(b"hello world") == "Xk~0{Zy<MXa%^M"


def test_decode_known_vectors():
    assert decode("W&") == b"f"
    assert decode("W^Zp|VR8") == b"foobar"
    assert decode("Xk~0{Zy<MXa%^M") == b"hello world"


def test_zero_and_max_groups():
    assert encode(b"\x00\x00\x00\x00") == "00000"
    assert encode(b"\xff\xff\xff\xff") == "|NsC0"
    assert decode("|NsC0") == b"\xff\xff\xff\xff"


def test_alphabet_is_85_unique_chars():
    assert len(ALPHABET) == 85
    assert len(set(ALPHABET)) == 85


def test_matches_stdlib_oracle_all_lengths():
    rng = random.Random(3)
    for n in range(0, 65):
        data = bytes(rng.randrange(256) for _ in range(n))
        assert encode(data).encode("ascii") == base64.b85encode(data)
        assert decode(base64.b85encode(data)) == data


def test_roundtrip_all_byte_values():
    data = bytes(range(256)) * 4
    assert decode(encode(data)) == data


def test_roundtrip_random():
    rng = random.Random(11)
    for n in (1, 2, 3, 5, 100, 999):
        data = bytes(rng.randrange(256) for _ in range(n))
        assert decode(encode(data)) == data


def test_partial_group_lengths():
    # n leftover bytes -> n+1 chars, no padding character.
    assert [len(encode(b"x" * n)) for n in range(1, 10)] == \
        [2, 3, 4, 5, 7, 8, 9, 10, 12]


def test_decode_accepts_bytes_and_bytearray_input():
    assert decode(b"W^Zp|VR8") == b"foobar"
    assert encode(bytearray(b"foo")) == encode(b"foo")


def test_invalid_character_rejected():
    for bad in ("W^Zp|VR\"", "hello world", "abc\\de", "éé"):
        with pytest.raises(ValueError):
            decode(bad)


def test_impossible_length_rejected():
    for bad in ("W", "W^Zp|V", "0123456789A"):  # lengths 1, 6, 11
        with pytest.raises(ValueError):
            decode(bad)


def test_group_exceeding_32_bits_rejected():
    # '~~~~~' is 85**5 - 1, well over 2**32 - 1.
    with pytest.raises(ValueError):
        decode("~~~~~")


def test_wrong_types_rejected():
    with pytest.raises(ValueError):
        encode("foobar")
    with pytest.raises(ValueError):
        decode(12345)
