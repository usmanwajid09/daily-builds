"""Tests for lz77_compressor."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lz77_compressor.lz77_compressor import (
    analyze,
    compress,
    compress_text,
    decompress,
    decompress_text,
)


def test_empty():
    assert compress(b"") == []
    assert decompress([]) == b""


def test_single_byte_literal():
    assert compress(b"a") == [(0, 0, ord("a"))]
    assert decompress([(0, 0, ord("a"))]) == b"a"


def test_round_trip_various():
    for data in [b"hello world", b"abababababab", b"mississippi",
                 bytes(range(256)), b"the cat sat on the mat " * 5]:
        assert decompress(compress(data)) == data


def test_run_uses_overlapping_copy():
    tokens = compress(b"a" * 50)
    assert decompress(tokens) == b"a" * 50
    assert len(tokens) < 10  # far fewer tokens than bytes
    assert any(offset == 1 and length > 1 for offset, length, _ in tokens)


def test_repetitive_text_compresses():
    result = analyze(b"abcabcabcabcabcabcabcabc")
    assert result["compression_ratio"] < 1.0
    assert result["round_trip_ok"] is True


def test_ends_inside_match():
    data = b"xyzxyz"
    tokens = compress(data)
    assert decompress(tokens) == data
    assert tokens[-1][2] is None


def test_text_helpers_unicode():
    text = "héllo héllo héllo"
    assert decompress_text(compress_text(text)) == text


def test_small_window_still_round_trips():
    data = b"abcdefghij" * 4
    assert decompress(compress(data, window_size=5, lookahead=4)) == data


def test_lookahead_caps_match_length():
    tokens = compress(b"a" * 100, lookahead=5)
    assert all(length <= 5 for _, length, _ in tokens)
    assert decompress(tokens) == b"a" * 100


def test_bytearray_accepted():
    assert decompress(compress(bytearray(b"abcabc"))) == b"abcabc"


def test_analyze_fields():
    result = analyze(b"hello hello hello")
    assert result["original_size"] == 17
    assert result["estimated_size"] == 3 * result["token_count"]
    assert result["round_trip_ok"] is True


def test_analyze_empty():
    result = analyze(b"")
    assert result["token_count"] == 0
    assert result["compression_ratio"] == 0.0
    assert result["round_trip_ok"] is True


def test_validation_compress():
    with pytest.raises(ValueError):
        compress("not bytes")
    with pytest.raises(ValueError):
        compress(b"abc", window_size=0)
    with pytest.raises(ValueError):
        compress(b"abc", lookahead=-1)
    with pytest.raises(ValueError):
        compress_text(b"bytes not str")


def test_validation_decompress():
    with pytest.raises(ValueError):
        decompress("tokens")
    with pytest.raises(ValueError):
        decompress([(0, 0)])                    # not a 3-tuple
    with pytest.raises(ValueError):
        decompress([(0, 3, 97)])                # length with offset 0
    with pytest.raises(ValueError):
        decompress([(5, 2, 97)])                # offset beyond output
    with pytest.raises(ValueError):
        decompress([(0, 0, 256)])               # literal out of range
    with pytest.raises(ValueError):
        decompress([(0, 0, None), (0, 0, 97)])  # None only allowed last
    with pytest.raises(ValueError):
        decompress([(-1, 0, 97)])
