"""Tests for fibonacci_coder."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from fibonacci_coder.fibonacci_coder import (
    analyze, decode, decode_prefix, decode_sequence, encode,
    encode_sequence, zeckendorf,
)


def test_known_codewords():
    assert [encode(n) for n in range(1, 11)] == [
        "11", "011", "0011", "1011", "00011",
        "10011", "01011", "000011", "100011", "010011"]


def test_codeword_shape():
    for n in range(1, 500):
        code = encode(n)
        assert code.endswith("11") and "11" not in code[:-1]


def test_zeckendorf():
    assert zeckendorf(1) == [1]
    assert zeckendorf(10) == [8, 2]
    assert zeckendorf(100) == [89, 8, 3]
    assert all(sum(zeckendorf(n)) == n for n in range(1, 500))


def test_zeckendorf_no_consecutive():
    fibs = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]
    for n in range(1, 200):
        idx = [fibs.index(w) for w in zeckendorf(n)]
        assert all(a - b > 1 for a, b in zip(idx, idx[1:]))


def test_decode_known():
    assert decode("11") == 1 and decode("1011") == 4 and decode("00011") == 5


def test_round_trip_range_and_large():
    assert all(decode(encode(n)) == n for n in range(1, 1000))
    for n in (10**6, 10**12, 2**64):
        assert decode(encode(n)) == n


def test_decode_prefix_offset():
    bits = encode(4) + encode(100)
    value, pos = decode_prefix(bits)
    assert (value, pos) == (4, 4)
    assert decode_prefix(bits, pos) == (100, len(bits))


def test_sequence_round_trip():
    for values in ([], [1], [1, 1, 1], list(range(1, 50)), [1000, 1, 999]):
        assert decode_sequence(encode_sequence(values)) == values


def test_analyze():
    result = analyze([1] * 16)
    assert result["bits_used"] == 32 and result["naive_bits"] == 512
    assert result["round_trip_ok"] is True
    assert result["avg_bits_per_value"] == 2.0


def test_analyze_empty():
    result = analyze([])
    assert result["count"] == 0 and result["compression_ratio"] == 0.0
    assert result["round_trip_ok"] is True


def test_validation_non_positive():
    for bad in (0, -1, -100):
        with pytest.raises(ValueError):
            encode(bad)
    with pytest.raises(ValueError):
        encode_sequence([1, 0])
    with pytest.raises(ValueError):
        zeckendorf(0)


def test_validation_types():
    for bad in (1.5, "3", True, None):
        with pytest.raises(ValueError):
            encode(bad)
    with pytest.raises(ValueError):
        encode_sequence("123")
    with pytest.raises(ValueError):
        decode(11)


def test_validation_bad_bits():
    for bad in ("", "012", "abc"):
        with pytest.raises(ValueError):
            decode(bad)


def test_validation_truncated():
    with pytest.raises(ValueError):
        decode("0")            # no terminating 11
    with pytest.raises(ValueError):
        decode("010")          # no terminating 11
    with pytest.raises(ValueError):
        decode_sequence(encode(5) + "010")


def test_validation_trailing_and_offset():
    with pytest.raises(ValueError):
        decode("1111")         # two codewords, decode expects one
    with pytest.raises(ValueError):
        decode_prefix("11", offset=2)
    with pytest.raises(ValueError):
        decode_prefix("11", offset=-1)
