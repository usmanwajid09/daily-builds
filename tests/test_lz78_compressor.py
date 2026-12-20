"""Tests for lz78_compressor."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lz78_compressor.lz78_compressor import (compress, compression_stats,
                                             decode_tokens, decompress,
                                             encode_tokens)


def test_empty():
    assert encode_tokens(b"") == []
    assert decode_tokens([]) == b""
    assert decompress(compress(b"")) == b""


def test_single_byte():
    assert encode_tokens(b"a") == [(0, 97)]
    assert decode_tokens([(0, 97)]) == b"a"


def test_known_tokens():
    assert encode_tokens(b"abababab") == \
        [(0, 97), (0, 98), (1, 98), (3, 97), (2, None)]


def test_roundtrip_text():
    data = b"the quick brown fox jumps over the lazy dog " * 50
    assert decode_tokens(encode_tokens(data)) == data
    assert decompress(compress(data)) == data


def test_roundtrip_random_bytes():
    rng = random.Random(3)
    data = bytes(rng.randrange(256) for _ in range(2000))
    assert decompress(compress(data)) == data


def test_roundtrip_all_byte_values():
    data = bytes(range(256)) * 4
    assert decompress(compress(data)) == data


def test_repetitive_compresses_well():
    data = b"abcabcabc" * 1000
    assert len(compress(data)) < len(data) // 4


def test_dictionary_grows_sublinearly():
    # A single repeated byte yields phrases of length 1,2,3,... so the
    # token count grows like sqrt(2n), not n.
    tokens = encode_tokens(b"a" * 10_000)
    assert len(tokens) < 200


def test_bytearray_input_accepted():
    assert decompress(compress(bytearray(b"hello hello"))) == b"hello hello"


def test_stats():
    stats = compression_stats(b"hello hello hello" * 100)
    assert stats["original_bytes"] == 1700
    assert stats["compressed_bytes"] < stats["original_bytes"]
    assert 0 < stats["ratio"] < 1
    assert stats["dictionary_phrases"] == stats["tokens"] + 1 or \
        stats["dictionary_phrases"] == stats["tokens"]


def test_stats_empty():
    stats = compression_stats(b"")
    assert stats["tokens"] == 0 and stats["ratio"] == 0.0


def test_invalid_input_type():
    with pytest.raises(ValueError):
        encode_tokens("a string")
    with pytest.raises(ValueError):
        compress(123)


def test_invalid_tokens():
    with pytest.raises(ValueError):
        decode_tokens([(5, 97)])          # index not yet in dictionary
    with pytest.raises(ValueError):
        decode_tokens([(0, 256)])         # byte out of range
    with pytest.raises(ValueError):
        decode_tokens([("x", 97)])
    with pytest.raises(ValueError):
        decode_tokens([(0,)])             # not a pair
    with pytest.raises(ValueError):
        decode_tokens(b"not tokens")


def test_truncated_blob():
    blob = compress(b"hello hello hello" * 20)
    with pytest.raises(ValueError):
        decompress(blob[:3])              # short header
    with pytest.raises(ValueError):
        decompress(blob[:-2])             # truncated payload


def test_none_token_only_from_phrase():
    # Ending exactly on a known phrase gives a trailing None token.
    tokens = encode_tokens(b"aa")
    assert tokens == [(0, 97), (1, None)]
    assert decode_tokens(tokens) == b"aa"
