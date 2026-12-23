"""Tests for golomb_coding (known codes, round-trips, validation)."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from golomb_coding.golomb_coding import (
    decode,
    decode_bytes,
    decode_rice,
    encode,
    encode_rice,
    encode_to_bytes,
    encode_value,
    suggest_m,
)


def test_known_code_m10():
    # q=4 -> '11110', r=2 < cutoff 6 -> '010' (3 bits)
    assert encode_value(42, 10) == "11110010"
    # q=4 -> '11110', r=7 >= cutoff 6 -> 7+6=13 -> '1101' (4 bits)
    assert encode_value(47, 10) == "111101101"
    assert decode("11110010", 10) == [42]
    assert decode("111101101", 10) == [47]


def test_known_codes_small_m():
    assert encode_value(0, 10) == "0000"    # q=0, r=0 in 3 bits
    assert encode_value(5, 4) == "1001"     # Rice k=2: q=1, r=1
    assert encode_value(0, 1) == "0"        # m=1 is pure unary
    assert encode_value(3, 1) == "1110"
    assert encode_value(0, 2) == "00"
    assert encode_value(1, 2) == "01"
    assert encode_value(2, 2) == "100"


def test_round_trip_various_m():
    values = [0, 1, 2, 3, 5, 9, 10, 42, 100, 255, 1000]
    for m in (1, 2, 3, 4, 5, 7, 10, 16, 100):
        assert decode(encode(values, m), m) == values


def test_round_trip_random_geometric():
    rng = random.Random(7)
    values = [int(rng.expovariate(1 / 15)) for _ in range(500)]
    for m in (3, 10, 11, 32):
        assert decode(encode(values, m), m) == values


def test_empty_input():
    assert encode([], 10) == ""
    assert decode("", 10) == []
    assert encode_to_bytes([], 10) == b""
    assert decode_bytes(b"", 10, 0) == []


def test_bytes_round_trip():
    values = [0, 1, 2, 10, 42, 300, 7]
    packed = encode_to_bytes(values, 10)
    assert isinstance(packed, bytes)
    assert decode_bytes(packed, 10, len(values)) == values
    # Padding bits are ignored via count, not decoded as extra zeros.
    assert decode_bytes(packed, 10, 3) == values[:3]


def test_rice_matches_golomb_power_of_two():
    values = [0, 1, 5, 17, 63, 64, 200]
    for k in (0, 1, 2, 4, 6):
        assert encode_rice(values, k) == encode(values, 2 ** k)
        assert decode_rice(encode_rice(values, k), k) == values


def test_decode_with_count():
    bits = encode([5, 6, 7], 4)
    assert decode(bits, 4, count=2) == [5, 6]
    assert decode(bits, 4, count=0) == []
    with pytest.raises(ValueError):
        decode(bits, 4, count=4)


def test_prefix_free_concatenation():
    # Each code decodes unambiguously back-to-back.
    singles = [encode_value(v, 7) for v in range(30)]
    assert decode("".join(singles), 7) == list(range(30))


def test_suggest_m():
    assert suggest_m(0) == 1
    assert suggest_m(1) == 1
    assert suggest_m(20) == 14
    assert suggest_m(100) == 69
    for bad in (-1, "x", None, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            suggest_m(bad)


def test_invalid_m_rejected():
    for bad in (0, -1, 2.5, "10", None, True, 2 ** 32):
        with pytest.raises(ValueError):
            encode_value(5, bad)
        with pytest.raises(ValueError):
            encode([1], bad)
        with pytest.raises(ValueError):
            decode("0", bad)


def test_invalid_values_rejected():
    for bad in (-1, -100, 1.5, "3", None, True):
        with pytest.raises(ValueError):
            encode_value(bad, 10)
        with pytest.raises(ValueError):
            encode([1, bad], 10)
    with pytest.raises(ValueError):
        encode("123", 10)
    with pytest.raises(ValueError):
        encode(42, 10)


def test_invalid_bits_rejected():
    for bad in ("012", "abc", "10 01", 101, None, b"101"):
        with pytest.raises(ValueError):
            decode(bad, 10)


def test_truncated_bits_rejected():
    with pytest.raises(ValueError):
        decode("111", 10)        # unterminated unary
    with pytest.raises(ValueError):
        decode("0", 10)          # missing remainder bits
    with pytest.raises(ValueError):
        decode("0111", 10)       # head >= cutoff but 4th bit missing
    with pytest.raises(ValueError):
        decode_bytes(b"\xff", 10, 5)


def test_invalid_k_and_count_rejected():
    for bad in (-1, 32, 1.5, "2", True):
        with pytest.raises(ValueError):
            encode_rice([1], bad)
    for bad in (-1, 1.5, "2", True):
        with pytest.raises(ValueError):
            decode("0", 1, count=bad)
    with pytest.raises(ValueError):
        decode_bytes("not bytes", 10, 1)
