"""Tests for ppm_compressor."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from ppm_compressor.ppm_compressor import (
    compress, decompress, estimate_bits, evaluate, order0_bits)

TEXT = b"the quick brown fox jumps over the lazy dog. " * 30


def test_empty_round_trip():
    packed = compress(b"")
    assert decompress(packed) == b""


def test_single_and_short_round_trip():
    for data in (b"A", b"AB", b"hello", b"\x00\xff\x00\xff"):
        assert decompress(compress(data)) == data


def test_text_round_trip():
    assert decompress(compress(TEXT)) == TEXT


def test_repetitive_round_trip_and_beats_order0():
    data = b"abcabcabcabc" * 100
    packed = compress(data)
    assert decompress(packed) == data
    assert len(packed) * 8 < order0_bits(data)
    assert estimate_bits(data, order=3) < order0_bits(data)


def test_text_beats_order0_bits():
    stats = evaluate(TEXT, order=3)
    assert stats["ppm_bits_per_byte"] < stats["order0_bits_per_byte"]
    assert stats["compressed_bytes"] * 8 < stats["order0_bits"] + 8 * 9


def test_random_round_trip():
    rng = random.Random(42)
    for size in (1, 50, 500, 3000):
        data = bytes(rng.randrange(256) for _ in range(size))
        assert decompress(compress(data)) == data


def test_all_byte_values_round_trip():
    data = bytes(range(256)) * 4
    assert decompress(compress(data)) == data


def test_various_orders_round_trip():
    for order in (0, 1, 2, 3, 5, 8):
        assert decompress(compress(TEXT, order=order)) == TEXT


def test_higher_order_not_worse_on_text():
    assert estimate_bits(TEXT, order=3) < estimate_bits(TEXT, order=0)


def test_header_format():
    packed = compress(b"hello", order=2)
    assert packed[:4] == b"PPM1"
    assert packed[4] == 2
    assert int.from_bytes(packed[5:9], "big") == 5


def test_estimate_bits_positive_and_scales():
    small = estimate_bits(b"abcabcabc", order=2)
    big = estimate_bits(b"abcabcabc" * 100, order=2)
    assert 0 < small < big
    # Repetition makes later bytes much cheaper per byte.
    assert big / 900 < small / 9


def test_order0_bits_known_value():
    # Two equally likely symbols: exactly 1 bit per byte.
    assert order0_bits(b"abab") == pytest.approx(4.0)
    assert order0_bits(b"aaaa") == pytest.approx(0.0)


def test_bytearray_input_accepted():
    assert decompress(compress(bytearray(b"hello hello"))) == b"hello hello"


def test_invalid_order():
    with pytest.raises(ValueError):
        compress(b"data", order=-1)
    with pytest.raises(ValueError):
        compress(b"data", order=9)
    with pytest.raises(TypeError):
        compress(b"data", order="3")
    with pytest.raises(TypeError):
        compress(b"data", order=True)


def test_corrupt_streams():
    with pytest.raises(ValueError):
        decompress(b"")
    with pytest.raises(ValueError):
        decompress(b"XXXX" + compress(b"hello")[4:])   # bad magic
    with pytest.raises(ValueError):
        decompress(compress(b"hello")[:9])             # missing payload
    bad_order = bytearray(compress(b"hello"))
    bad_order[4] = 99
    with pytest.raises(ValueError):
        decompress(bytes(bad_order))


def test_invalid_input_types_and_empty_baseline():
    with pytest.raises(TypeError):
        compress("not bytes")
    with pytest.raises(TypeError):
        decompress(123)
    with pytest.raises(ValueError):
        order0_bits(b"")
    with pytest.raises(ValueError):
        evaluate(b"")
