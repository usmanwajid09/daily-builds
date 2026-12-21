"""Tests for lzw_compressor."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lzw_compressor.lzw_compressor import (
    compression_ratio, compress, decompress, lzw_decode, lzw_encode,
    pack_codes, unpack_codes)


def test_empty_round_trip():
    assert lzw_encode(b"") == []
    assert lzw_decode([]) == b""
    assert decompress(compress(b"")) == b""


def test_single_byte():
    assert lzw_encode(b"A") == [65]
    assert decompress(compress(b"A")) == b"A"


def test_known_codes():
    # A B then AB=256, BA=257 added; longest matches give this stream.
    assert lzw_encode(b"ABABABAB") == [65, 66, 256, 258, 66]
    assert lzw_decode([65, 66, 256, 258, 66]) == b"ABABABAB"


def test_text_round_trip():
    data = b"the quick brown fox jumps over the lazy dog. " * 20
    assert decompress(compress(data)) == data


def test_repetitive_round_trip_and_shrinks():
    data = b"abcabcabcabc" * 100
    packed = compress(data)
    assert decompress(packed) == data
    assert len(packed) < len(data) // 4
    assert compression_ratio(data, packed) < 0.25


def test_run_kwkwk_round_trip():
    data = b"A" * 5000
    assert decompress(compress(data)) == data
    assert len(compress(data)) < 200


def test_random_round_trip():
    rng = random.Random(42)
    for size in (1, 10, 255, 1000, 5000):
        data = bytes(rng.randrange(256) for _ in range(size))
        assert decompress(compress(data)) == data


def test_all_byte_values_round_trip():
    data = bytes(range(256)) * 4
    assert decompress(compress(data)) == data


def test_pack_unpack_codes_round_trip():
    codes = lzw_encode(b"mississippi river mississippi" * 10)
    assert unpack_codes(pack_codes(codes)) == codes
    assert unpack_codes(pack_codes([])) == []


def test_dictionary_growth_beyond_9_bits():
    # Enough distinct patterns to push codes past 511 (10+ bits).
    rng = random.Random(3)
    data = bytes(rng.randrange(256) for _ in range(20000))
    codes = lzw_encode(data)
    assert max(codes) > 511
    assert decompress(compress(data)) == data


def test_small_dictionary_freezes_and_round_trips():
    data = b"abcdefgh" * 500
    packed = compress(data, max_dict_size=300)
    assert decompress(packed, max_dict_size=300) == data
    assert max(lzw_encode(data, max_dict_size=300)) < 300


def test_bytearray_input_accepted():
    assert decompress(compress(bytearray(b"hello hello"))) == b"hello hello"


def test_invalid_input_types():
    with pytest.raises(TypeError):
        lzw_encode("not bytes")
    with pytest.raises(TypeError):
        compress(123)
    with pytest.raises(TypeError):
        lzw_decode("65,66")
    with pytest.raises(TypeError):
        lzw_decode([65, "B"])
    with pytest.raises(TypeError):
        lzw_decode([True])


def test_invalid_codes():
    with pytest.raises(ValueError):
        lzw_decode([-1])
    with pytest.raises(ValueError):
        lzw_decode([256])          # first code must be a single byte
    with pytest.raises(ValueError):
        lzw_decode([65, 999])      # beyond the dictionary


def test_truncated_packed_data():
    packed = compress(b"hello world hello world")
    with pytest.raises(ValueError):
        decompress(packed[:2])     # header incomplete
    with pytest.raises(ValueError):
        decompress(packed[:5])     # codes truncated


def test_bad_max_dict_size_and_ratio():
    with pytest.raises(ValueError):
        compress(b"data", max_dict_size=100)
    with pytest.raises(TypeError):
        compress(b"data", max_dict_size="big")
    with pytest.raises(ValueError):
        compression_ratio(b"", b"x")
