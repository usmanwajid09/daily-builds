"""Tests for move_to_front_transform."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from move_to_front_transform.move_to_front_transform import (
    analyze, decode_text, encode_text, mtf_decode, mtf_encode,
)


def test_known_text_example():
    indices, alphabet = encode_text("banana")
    assert alphabet == "abn"
    assert indices == [1, 1, 2, 1, 1, 1]
    assert decode_text(indices, alphabet) == "banana"


def test_repeated_symbol_becomes_zeros():
    indices = mtf_encode(b"aaaa")
    assert indices[0] == ord("a") and indices[1:] == [0, 0, 0]


def test_bytes_round_trip():
    for data in (b"", b"a", b"hello world", bytes(range(256)),
                 bytes(range(255, -1, -1)), b"\x00\x00\xff\x00"):
        assert mtf_decode(mtf_encode(data)) == data


def test_list_round_trip_with_alphabet():
    symbols = ["red", "blue", "red", "green", "blue"]
    alphabet = ["red", "green", "blue"]
    indices = mtf_encode(symbols, alphabet)
    assert mtf_decode(indices, alphabet) == symbols


def test_custom_byte_alphabet():
    indices = mtf_encode(b"abca", alphabet=b"abc")
    assert indices == [0, 1, 2, 2]
    assert mtf_decode(indices, alphabet=b"abc") == [97, 98, 99, 97]


def test_text_round_trip_and_empty():
    for text in ("", "a", "mississippi", "the quick brown fox"):
        indices, alphabet = encode_text(text)
        assert decode_text(indices, alphabet) == text


def test_alphabet_not_mutated():
    alphabet = ["a", "b", "c"]
    mtf_encode(["c", "a"], alphabet)
    assert alphabet == ["a", "b", "c"]


def test_analyze_repetitive():
    result = analyze(b"aaaaaaaaaa")
    assert result["count"] == 10
    assert result["zero_fraction"] == 0.9
    assert result["round_trip_ok"] is True
    assert result["entropy_bits"] < 1.0


def test_analyze_empty():
    result = analyze(b"")
    assert result["count"] == 0 and result["entropy_bits"] == 0.0
    assert result["round_trip_ok"] is True


def test_analyze_varied_has_high_entropy():
    result = analyze(bytes(range(256)))
    assert result["max_index"] == 255
    assert result["entropy_bits"] == pytest.approx(8.0)
    assert result["zero_fraction"] == 1 / 256  # only byte 0


def test_validation_symbol_not_in_alphabet():
    with pytest.raises(ValueError):
        mtf_encode(b"abz", alphabet=b"abc")
    with pytest.raises(ValueError):
        mtf_encode(["x"], alphabet=["a", "b"])


def test_validation_alphabet():
    with pytest.raises(ValueError):
        mtf_encode(["a"], alphabet=["a", "a"])   # duplicate
    with pytest.raises(ValueError):
        mtf_encode(["a"], alphabet=[])           # empty
    with pytest.raises(ValueError):
        mtf_encode(["a"])                        # alphabet required
    with pytest.raises(ValueError):
        mtf_decode([0], alphabet=123)


def test_validation_indices():
    for bad in ([256], [-1], [1.5], [True], ["0"]):
        with pytest.raises(ValueError):
            mtf_decode(bad)
    with pytest.raises(ValueError):
        mtf_decode("012")


def test_validation_types():
    with pytest.raises(ValueError):
        mtf_encode("banana")       # use encode_text for strings
    with pytest.raises(ValueError):
        mtf_encode(123)
    with pytest.raises(ValueError):
        encode_text(b"banana")
    with pytest.raises(ValueError):
        decode_text([0], "")
    with pytest.raises(ValueError):
        analyze("not bytes")
