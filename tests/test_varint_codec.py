"""Tests for varint_codec (LEB128 unsigned + zigzag signed)."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from varint_codec.varint_codec import (
    decode_list,
    decode_signed,
    decode_unsigned,
    encode_list,
    encode_signed,
    encode_unsigned,
    encoded_length,
    zigzag_decode,
    zigzag_encode,
)


def test_protobuf_examples():
    assert encode_unsigned(1).hex() == "01"
    assert encode_unsigned(300).hex() == "ac02"   # protobuf docs example
    assert decode_unsigned(bytes.fromhex("ac02")) == (300, 2)
    assert encode_list([3, 270, 86942]).hex() == "038e029ea705"
    assert decode_list(bytes.fromhex("038e029ea705")) == [3, 270, 86942]


def test_unsigned_boundaries():
    assert encode_unsigned(0) == b"\x00"
    assert encode_unsigned(127) == b"\x7f"
    assert encode_unsigned(128) == b"\x80\x01"
    assert encode_unsigned(16383) == b"\xff\x7f"
    assert encode_unsigned(16384) == b"\x80\x80\x01"
    assert encode_unsigned(2**64 - 1) == b"\xff" * 9 + b"\x01"
    assert len(encode_unsigned(2**64 - 1)) == 10


def test_unsigned_round_trip_random():
    rng = random.Random(42)
    for _ in range(500):
        value = rng.randrange(0, 2**64)
        decoded, pos = decode_unsigned(encode_unsigned(value))
        assert decoded == value
        assert pos == encoded_length(value)


def test_zigzag_mapping():
    assert [zigzag_encode(v) for v in (0, -1, 1, -2, 2, -3, 3)] == \
        [0, 1, 2, 3, 4, 5, 6]
    assert [zigzag_decode(v) for v in range(7)] == [0, -1, 1, -2, 2, -3, 3]
    assert zigzag_encode(-(2**63)) == 2**64 - 1
    assert zigzag_encode(2**63 - 1) == 2**64 - 2


def test_signed_round_trip():
    for value in (0, -1, 1, -64, 63, 64, -8192, 10**12, -(10**12),
                  -(2**63), 2**63 - 1):
        decoded, _ = decode_signed(encode_signed(value))
        assert decoded == value
    assert encode_signed(-1) == b"\x01"   # small negatives stay 1 byte
    assert encode_signed(-64) == b"\x7f"


def test_decode_with_offset():
    blob = encode_unsigned(300) + encode_unsigned(7)
    value, pos = decode_unsigned(blob)
    assert (value, pos) == (300, 2)
    assert decode_unsigned(blob, pos) == (7, 3)
    with pytest.raises(ValueError, match="offset"):
        decode_unsigned(blob, 99)
    with pytest.raises(ValueError, match="offset"):
        decode_unsigned(blob, -1)


def test_encoded_length():
    assert encoded_length(0) == 1
    assert encoded_length(127) == 1
    assert encoded_length(128) == 2
    assert encoded_length(300) == 2
    assert encoded_length(2**64 - 1) == 10
    assert encoded_length(-1, signed=True) == 1
    assert encoded_length(-(2**63), signed=True) == 10
    for value in (0, 5, 1000, 2**35, 2**63):
        assert encoded_length(value) == len(encode_unsigned(value))


def test_list_round_trips():
    assert encode_list([]) == b""
    assert decode_list(b"") == []
    values = [0, 1, 127, 128, 300, 2**64 - 1]
    assert decode_list(encode_list(values)) == values
    signed = [0, -1, 1, -300, 300, -(2**63), 2**63 - 1]
    assert decode_list(encode_list(signed, signed=True), signed=True) == signed


def test_truncated_rejected():
    for bad in (b"\x80", b"\xff", b"\xac", b"\xff" * 9):
        with pytest.raises(ValueError, match="truncated"):
            decode_unsigned(bad)
    with pytest.raises(ValueError, match="truncated"):
        decode_list(encode_unsigned(1) + b"\x80")


def test_overflow_rejected():
    with pytest.raises(ValueError, match="overflow"):
        decode_unsigned(b"\xff" * 9 + b"\x02")   # 10th byte > 1
    with pytest.raises(ValueError, match="overflow"):
        decode_unsigned(b"\xff" * 10 + b"\x01")  # 11 bytes
    with pytest.raises(ValueError, match="overflow"):
        decode_unsigned(b"\x80" * 10 + b"\x00")


def test_noncanonical_rejected_by_default():
    with pytest.raises(ValueError, match="non-canonical"):
        decode_unsigned(b"\x80\x00")             # 0 in two bytes
    with pytest.raises(ValueError, match="non-canonical"):
        decode_unsigned(b"\x81\x80\x80\x00")     # 1 in four bytes
    assert decode_unsigned(b"\x80\x00", allow_noncanonical=True) == (0, 2)
    assert decode_list(b"\x80\x00\x01", allow_noncanonical=True) == [0, 1]


def test_encode_out_of_range():
    with pytest.raises(ValueError):
        encode_unsigned(-1)
    with pytest.raises(ValueError):
        encode_unsigned(2**64)
    with pytest.raises(ValueError):
        encode_signed(2**63)
    with pytest.raises(ValueError):
        encode_signed(-(2**63) - 1)
    with pytest.raises(ValueError):
        encoded_length(-1)


def test_type_validation():
    for bad in ("5", 1.5, None, True, b"\x01"):
        with pytest.raises(ValueError):
            encode_unsigned(bad)
    with pytest.raises(ValueError):
        decode_unsigned("ac02")
    with pytest.raises(ValueError):
        decode_list(123)


def test_bytearray_input():
    assert decode_unsigned(bytearray.fromhex("ac02")) == (300, 2)
    assert decode_list(memoryview(bytes.fromhex("0102"))) == [1, 2]
