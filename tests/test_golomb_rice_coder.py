"""Tests for golomb_rice_coder."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from golomb_rice_coder.golomb_rice_coder import (average_bits, decode_value,
                                                 decode_values, encode_value,
                                                 encode_values, optimal_k,
                                                 optimal_m, rice_decode,
                                                 rice_encode)


def test_rice_known_codes():
    # k=2 (m=4): q in unary, low 2 bits as remainder.
    assert rice_encode(0, 2) == "0" + "00"
    assert rice_encode(3, 2) == "0" + "11"
    assert rice_encode(4, 2) == "10" + "00"
    assert rice_encode(9, 2) == "110" + "01"


def test_golomb_known_codes():
    # m=5: b=3, cutoff=3; remainders 0..2 use 2 bits, 3..4 use 3 bits.
    assert encode_value(0, 5) == "0" + "00"
    assert encode_value(2, 5) == "0" + "10"
    assert encode_value(3, 5) == "0" + "110"
    assert encode_value(4, 5) == "0" + "111"
    assert encode_value(5, 5) == "10" + "00"


def test_m1_is_pure_unary():
    assert encode_value(0, 1) == "0"
    assert encode_value(4, 1) == "11110"
    assert decode_value("11110", 1) == (4, 5)


def test_roundtrip_single_values_all_m():
    for m in [1, 2, 3, 5, 7, 10, 16, 100]:
        for n in range(0, 300):
            bits = encode_value(n, m)
            assert decode_value(bits, m) == (n, len(bits))


def test_roundtrip_rice_all_k():
    for k in range(0, 10):
        for n in [0, 1, 5, 63, 64, 1000, 12345]:
            bits = rice_encode(n, k)
            assert rice_decode(bits, k) == (n, len(bits))


def test_concatenated_stream_decodes():
    values = [3, 0, 17, 1, 42]
    bits = "".join(encode_value(v, 6) for v in values)
    out, pos = [], 0
    for _ in values:
        value, pos = decode_value(bits, 6, pos)
        out.append(value)
    assert out == values and pos == len(bits)


def test_pack_unpack_rice():
    rng = random.Random(4)
    values = [rng.randrange(0, 50) for _ in range(1000)]
    packed, k = encode_values(values, k=3)
    assert k == 3
    assert decode_values(packed, len(values), k=3) == values


def test_pack_unpack_golomb():
    values = [0, 5, 1, 99, 3, 3, 250]
    packed, m = encode_values(values, m=7)
    assert m == 7
    assert decode_values(packed, len(values), m=7) == values


def test_pack_auto_optimal_k():
    values = [0] * 900 + [1] * 90 + [8] * 10
    packed, k = encode_values(values)
    assert k == optimal_k(values)
    assert decode_values(packed, len(values), k=k) == values


def test_empty_sequence():
    packed, k = encode_values([])
    assert packed == b"" and k == 0
    assert decode_values(b"", 0, k=0) == []


def test_geometric_data_compresses():
    rng = random.Random(3)
    gaps = []
    while len(gaps) < 10_000:
        gap = 0
        while rng.random() < 0.875:
            gap += 1
        gaps.append(gap)
    packed, k = encode_values(gaps)
    assert len(packed) < len(gaps) * 5 // 8  # <5 bits/value vs 8 fixed
    assert decode_values(packed, len(gaps), k=k) == gaps


def test_optimal_k_tracks_scale():
    assert optimal_k([0] * 100) == 0
    assert optimal_k([1000] * 100) >= 9
    small = optimal_k([1, 2, 1, 0, 3] * 20)
    large = optimal_k([100, 200, 150, 90] * 20)
    assert large > small


def test_optimal_m_and_average_bits():
    values = [7] * 500
    m = optimal_m(values)
    assert average_bits(values, m=m) <= average_bits(values, m=1)
    assert average_bits([0, 0, 0], k=0) == 1.0


def test_validation_values():
    with pytest.raises(ValueError):
        encode_value(-1, 4)
    with pytest.raises(ValueError):
        encode_value(1.5, 4)
    with pytest.raises(ValueError):
        encode_values([1, -2])
    with pytest.raises(ValueError):
        encode_values("123")
    with pytest.raises(ValueError):
        optimal_k([])


def test_validation_parameters():
    with pytest.raises(ValueError):
        encode_value(3, 0)
    with pytest.raises(ValueError):
        rice_encode(3, -1)
    with pytest.raises(ValueError):
        rice_encode(3, 32)
    with pytest.raises(ValueError):
        encode_values([1], k=2, m=4)
    with pytest.raises(ValueError):
        decode_values(b"\x00", 1)            # neither k nor m
    with pytest.raises(ValueError):
        decode_values(b"\x00", -1, k=2)


def test_truncated_bits():
    with pytest.raises(ValueError):
        decode_value("111", 4)               # unary never terminates
    with pytest.raises(ValueError):
        decode_value("0", 8)                 # missing remainder bits
    with pytest.raises(ValueError):
        decode_value("012", 4)               # invalid characters
