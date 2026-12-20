"""Tests for elias_gamma_coder."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from elias_gamma_coder.elias_gamma_coder import (
    analyze, code_length, decode, decode_prefix, decode_sequence,
    encode, encode_sequence,
)


def test_known_codewords():
    assert [encode(n) for n in (1, 2, 3, 4, 5, 6, 7, 8)] == [
        "1", "010", "011", "00100", "00101", "00110", "00111", "0001000"]


def test_code_length():
    assert [code_length(n) for n in (1, 2, 3, 4, 7, 8, 100)] == [1, 3, 3, 5, 5, 7, 13]
    assert all(len(encode(n)) == code_length(n) for n in range(1, 200))


def test_decode_known():
    assert decode("1") == 1 and decode("010") == 2 and decode("00101") == 5


def test_round_trip_range():
    assert all(decode(encode(n)) == n for n in range(1, 1000))


def test_round_trip_large():
    for n in (10**6, 10**12, 2**64, 2**64 - 1):
        assert decode(encode(n)) == n


def test_decode_prefix_offset():
    bits = encode(3) + encode(100)
    value, pos = decode_prefix(bits)
    assert (value, pos) == (3, 3)
    assert decode_prefix(bits, pos) == (100, len(bits))


def test_sequence_round_trip():
    for values in ([], [1], [1, 1, 1], list(range(1, 50)), [1000, 1, 999]):
        assert decode_sequence(encode_sequence(values)) == values


def test_sequence_is_prefix_free_concatenation():
    assert encode_sequence([1, 2, 3]) == "1" + "010" + "011"


def test_analyze_small_values_compress():
    result = analyze([1] * 16)
    assert result["bits_used"] == 16 and result["naive_bits"] == 512
    assert result["compression_ratio"] < 0.05 and result["round_trip_ok"] is True
    assert result["avg_bits_per_value"] == 1.0


def test_analyze_empty():
    result = analyze([])
    assert result["count"] == 0 and result["bits_used"] == 0
    assert result["compression_ratio"] == 0.0 and result["round_trip_ok"] is True


def test_validation_non_positive():
    for bad in (0, -1, -100):
        with pytest.raises(ValueError):
            encode(bad)
    with pytest.raises(ValueError):
        encode_sequence([1, 0, 2])


def test_validation_types():
    for bad in (1.5, "3", True, None):
        with pytest.raises(ValueError):
            encode(bad)
    with pytest.raises(ValueError):
        encode_sequence("123")
    with pytest.raises(ValueError):
        decode(101)


def test_validation_bad_bits():
    for bad in ("", "012", "abc", " 1"):
        with pytest.raises(ValueError):
            decode(bad)


def test_validation_truncated():
    with pytest.raises(ValueError):
        decode("0")          # zeros, no payload
    with pytest.raises(ValueError):
        decode("0010")       # promises 3 payload bits, gives 2
    with pytest.raises(ValueError):
        decode_sequence(encode(5) + "00")


def test_validation_trailing_and_offset():
    with pytest.raises(ValueError):
        decode("11")         # two codewords, decode expects one
    with pytest.raises(ValueError):
        decode_prefix("1", offset=1)
    with pytest.raises(ValueError):
        decode_prefix("1", offset=-1)
