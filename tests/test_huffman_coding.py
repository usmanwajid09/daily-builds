import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for huffman_coding.huffman."""

import pytest

from huffman_coding.huffman import (
    average_code_length,
    build_codes,
    build_frequency_table,
    build_tree,
    compress,
    compression_ratio,
    decode,
    encode,
    entropy,
)

TEXT = "the quick brown fox jumps over the lazy dog"


def test_frequency_table_counts_chars():
    assert build_frequency_table("aab") == {"a": 2, "b": 1}


def test_frequency_table_rejects_empty():
    with pytest.raises(ValueError):
        build_frequency_table("")


def test_frequency_table_rejects_non_string():
    with pytest.raises(TypeError):
        build_frequency_table(123)


def test_codes_are_prefix_free():
    codes = build_codes(build_tree(build_frequency_table(TEXT)))
    values = sorted(codes.values())
    for i, code in enumerate(values):
        for other in values[i + 1:]:
            assert not other.startswith(code)


def test_encode_decode_round_trip():
    root = build_tree(build_frequency_table(TEXT))
    codes = build_codes(root)
    bits, _ = encode(TEXT, codes)
    assert decode(bits, root) == TEXT


def test_encode_without_codes_round_trip():
    bits, codes = encode(TEXT)
    root = build_tree(build_frequency_table(TEXT))
    assert decode(bits, root) == TEXT
    assert set(codes) == set(TEXT)


def test_single_character_text():
    root = build_tree(build_frequency_table("aaaa"))
    codes = build_codes(root)
    assert codes == {"a": "0"}
    assert decode(encode("aaaa", codes)[0], root) == "aaaa"


def test_compressed_smaller_than_original():
    result = compress(TEXT)
    assert result["compressed_bits"] < result["original_bits"]
    assert result["compression_ratio"] < 1.0


def test_average_code_length_at_least_entropy():
    freq = build_frequency_table(TEXT)
    codes = build_codes(build_tree(freq))
    assert average_code_length(codes, freq) >= entropy(freq) - 1e-9


def test_entropy_of_uniform_text_is_zero():
    assert entropy({"a": 4}) == pytest.approx(0.0)


def test_compress_stats_match_text():
    result = compress(TEXT)
    assert result["original_bits"] == 8 * len(TEXT)
    assert result["compressed_bits"] == len(result["bits"])
    assert decode(result["bits"], result["tree"]) == TEXT


def test_decode_rejects_non_binary():
    root = build_tree(build_frequency_table(TEXT))
    with pytest.raises(ValueError):
        decode("0102", root)


def test_decode_rejects_truncated_bits():
    root = build_tree(build_frequency_table(TEXT))
    bits, _ = encode(TEXT)
    # Drop the last bit: the final code is incomplete.
    with pytest.raises(ValueError):
        decode(bits[:-1], root)


def test_encode_rejects_unknown_character():
    codes = {"a": "0", "b": "1"}
    with pytest.raises(ValueError):
        encode("abc", codes)


def test_compression_ratio_formula():
    assert compression_ratio("abcd", "0101") == pytest.approx(4 / 32)
