"""Tests for run_length_encoder."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from run_length_encoder.run_length_encoder import (
    analyze,
    decode,
    decode_from_bytes,
    encode,
    encode_to_bytes,
)


def test_encode_string():
    assert encode("aaabbbbbbccdaa") == [
        ("a", 3), ("b", 6), ("c", 2), ("d", 1), ("a", 2)]


def test_encode_bytes():
    assert encode(b"\x00\x00\xff\xff\xff") == [(0, 2), (255, 3)]


def test_empty():
    assert encode("") == []
    assert encode(b"") == []
    assert decode([]) == ""
    assert decode([], as_bytes=True) == b""


def test_single_and_alternating():
    assert encode("a") == [("a", 1)]
    assert encode("abab") == [("a", 1), ("b", 1), ("a", 1), ("b", 1)]


def test_round_trip_str_and_bytes():
    for data in ["hello", "aaaa", "abcabc", ""]:
        assert decode(encode(data)) == data
    for data in [b"hello", b"\x00" * 50, bytes(range(256)), b""]:
        assert decode(encode(data), as_bytes=True) == data


def test_packed_round_trip():
    data = b"aaabbbc"
    assert encode_to_bytes(data) == bytes((3, 97, 3, 98, 1, 99))
    assert decode_from_bytes(encode_to_bytes(data)) == data


def test_packed_long_run_splits():
    data = b"a" * 300
    packed = encode_to_bytes(data)
    assert packed == bytes((255, 97, 45, 97))
    assert decode_from_bytes(packed) == data


def test_packed_empty():
    assert encode_to_bytes(b"") == b""
    assert decode_from_bytes(b"") == b""


def test_analyze_runny_vs_alternating():
    runny = analyze("a" * 100 + "b" * 100)
    assert runny["run_count"] == 2
    assert runny["compression_ratio"] < 0.1
    assert runny["round_trip_ok"] is True
    alternating = analyze("ab" * 100)
    assert alternating["compression_ratio"] == 2.0


def test_analyze_bytes_and_empty():
    assert analyze(b"\x00" * 10)["packed_size"] == 2
    empty = analyze("")
    assert empty["run_count"] == 0
    assert empty["compression_ratio"] == 0.0


def test_unicode_string():
    text = "éééllo"
    assert encode(text) == [("é", 3), ("l", 2), ("o", 1)]
    assert decode(encode(text)) == text


def test_validation_encode():
    with pytest.raises(ValueError):
        encode(123)
    with pytest.raises(ValueError):
        encode(None)
    with pytest.raises(ValueError):
        encode_to_bytes("string not bytes")


def test_validation_decode():
    with pytest.raises(ValueError):
        decode("aaabbb")
    with pytest.raises(ValueError):
        decode([("a", 0)])
    with pytest.raises(ValueError):
        decode([("ab", 2)])
    with pytest.raises(ValueError):
        decode([(256, 2)])
    with pytest.raises(ValueError):
        decode([("a", 2), (98, 2)])  # mixed kinds
    with pytest.raises(ValueError):
        decode([("a",)])
    with pytest.raises(ValueError):
        decode_from_bytes(b"\x03")        # odd length
    with pytest.raises(ValueError):
        decode_from_bytes(bytes((0, 97)))  # zero count
