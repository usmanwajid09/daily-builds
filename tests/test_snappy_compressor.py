"""Tests for snappy_compressor."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from snappy_compressor.snappy_compressor import (
    compression_ratio, compress, decode_varint, decompress, encode_varint)


def test_empty_round_trip():
    assert compress(b"") == b"\x00"
    assert decompress(compress(b"")) == b""


def test_single_byte_and_short():
    for data in (b"A", b"AB", b"ABC", b"ABCD"):
        assert decompress(compress(data)) == data


def test_text_round_trip():
    data = b"the quick brown fox jumps over the lazy dog. " * 20
    assert decompress(compress(data)) == data


def test_repetitive_actually_compresses():
    data = b"abcabcabcabc" * 100
    packed = compress(data)
    assert decompress(packed) == data
    assert len(packed) < len(data) // 10
    assert compression_ratio(data, packed) < 0.1


def test_run_compresses_hard():
    data = b"A" * 5000
    packed = compress(data)
    assert decompress(packed) == data
    # 64-byte copies at 3 bytes each: ~5000/64*3 = 234 bytes.
    assert len(packed) < 260


def test_random_round_trip():
    rng = random.Random(42)
    for size in (1, 61, 255, 1000, 5000):
        data = bytes(rng.randrange(256) for _ in range(size))
        assert decompress(compress(data)) == data


def test_long_literal_round_trip():
    # Incompressible-ish data forces multi-byte literal lengths.
    rng = random.Random(9)
    data = bytes(rng.randrange(256) for _ in range(300))
    assert decompress(compress(data)) == data


def test_varint_round_trip():
    for value in (0, 1, 127, 128, 300, 16384, 2 ** 32, 2 ** 63 - 1):
        encoded = encode_varint(value)
        decoded, nxt = decode_varint(encoded)
        assert decoded == value and nxt == len(encoded)


def test_varint_with_offset():
    data = b"xx" + encode_varint(12345) + b"yy"
    assert decode_varint(data, 2) == (12345, 2 + len(encode_varint(12345)))


def test_copy4_block_decodes():
    # Hand-built: length 8, literal "abcd", copy-4 len 4 offset 4.
    block = bytes([8, (4 - 1) << 2]) + b"abcd" + \
        bytes([3 | ((4 - 1) << 2)]) + (4).to_bytes(4, "little")
    assert decompress(block) == b"abcdabcd"


def test_bytearray_input_accepted():
    assert decompress(compress(bytearray(b"hello hello"))) == b"hello hello"


def test_invalid_input_types():
    with pytest.raises(TypeError):
        compress("not bytes")
    with pytest.raises(TypeError):
        encode_varint(1.5)
    with pytest.raises(TypeError):
        encode_varint(True)


def test_invalid_varint():
    with pytest.raises(ValueError):
        encode_varint(-1)
    with pytest.raises(ValueError):
        decode_varint(b"\x80")            # truncated
    with pytest.raises(ValueError):
        decode_varint(b"\x80" * 20)       # overlong


def test_corrupt_blocks():
    with pytest.raises(ValueError):
        decompress(b"")                   # missing varint
    with pytest.raises(ValueError):
        decompress(bytes([10, (4 - 1) << 2]) + b"ab")  # truncated literal
    with pytest.raises(ValueError):
        decompress(bytes([4, 1, 0]))      # copy offset 0
    with pytest.raises(ValueError):
        # copy offset beyond produced bytes
        decompress(bytes([8, 0]) + b"A" + bytes([2 | (3 << 2), 5, 0]))
    with pytest.raises(ValueError):
        decompress(bytes([100, 0]) + b"A")  # length mismatch


def test_ratio_validation():
    with pytest.raises(ValueError):
        compression_ratio(b"", b"x")
    assert compression_ratio(b"abcd", b"ab") == 0.5
