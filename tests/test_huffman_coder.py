"""Tests for huffman_coder."""

import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from huffman_coder.huffman_coder import HuffmanCoder, build_codebook, entropy


def test_roundtrip_text():
    data = b"the quick brown fox jumps over the lazy dog" * 30
    coder = HuffmanCoder().fit(data)
    packed, nbits = coder.encode(data)
    assert coder.decode(packed, nbits) == data


def test_roundtrip_random_skewed():
    rng = random.Random(5)
    data = bytes(rng.choices(range(20), weights=[20 - i for i in range(20)],
                             k=5000))
    coder = HuffmanCoder().fit(data)
    packed, nbits = coder.encode(data)
    assert coder.decode(packed, nbits) == data
    assert len(packed) < len(data)


def test_single_symbol():
    coder = HuffmanCoder().fit(b"aaaaaaa")
    assert coder.codebook == {97: "0"}
    packed, nbits = coder.encode(b"aaaaaaa")
    assert nbits == 7
    assert coder.decode(packed, nbits) == b"aaaaaaa"


def test_two_symbols_one_bit_each():
    codes = build_codebook({97: 10, 98: 1})
    assert sorted(len(c) for c in codes.values()) == [1, 1]


def test_frequent_symbol_shorter_code():
    codes = build_codebook({97: 1000, 98: 10, 99: 10, 100: 10})
    assert len(codes[97]) < len(codes[98])


def test_prefix_free():
    rng = random.Random(1)
    codes = list(build_codebook(
        {i: rng.randint(1, 100) for i in range(50)}).values())
    for a in codes:
        for b in codes:
            if a is not b:
                assert not b.startswith(a)


def test_kraft_equality():
    codes = build_codebook({i: i + 1 for i in range(30)})
    assert sum(2 ** -len(c) for c in codes.values()) == pytest.approx(1.0)


def test_average_length_near_entropy():
    data = b"mississippi river flows slowly south" * 100
    coder = HuffmanCoder().fit(data)
    assert coder.entropy() <= coder.average_code_length() < coder.entropy() + 1


def test_entropy_uniform():
    assert entropy({i: 1 for i in range(8)}) == pytest.approx(3.0)
    assert entropy({97: 5}) == pytest.approx(0.0)


def test_deterministic_codebook():
    freq = Counter(b"deterministic huffman codes please" * 10)
    assert build_codebook(freq) == build_codebook(freq)


def test_encode_bits_decode_bits():
    coder = HuffmanCoder().fit(b"banana bandana")
    bits = coder.encode_bits(b"banana")
    assert set(bits) <= {"0", "1"}
    assert coder.decode_bits(bits) == b"banana"


def test_empty_encode():
    coder = HuffmanCoder().fit(b"abc")
    assert coder.encode(b"") == (b"", 0)
    assert coder.decode(b"", 0) == b""


def test_validation_fit():
    with pytest.raises(ValueError):
        HuffmanCoder().fit(b"")
    with pytest.raises(ValueError):
        HuffmanCoder().fit("text")
    with pytest.raises(ValueError):
        build_codebook({})
    with pytest.raises(ValueError):
        build_codebook({97: 0})
    with pytest.raises(ValueError):
        build_codebook({300: 5})


def test_validation_encode_decode():
    coder = HuffmanCoder().fit(b"abc")
    with pytest.raises(ValueError):
        coder.encode(b"abcd")             # 'd' not in codebook
    with pytest.raises(ValueError):
        HuffmanCoder().encode(b"a")       # not fitted
    with pytest.raises(ValueError):
        coder.decode_bits("012")
    with pytest.raises(ValueError):
        coder.decode(b"\x00", 99)         # bit_length too large
    with pytest.raises(ValueError):
        coder.decode(b"\x00", -1)


def test_truncated_bits_rejected():
    coder = HuffmanCoder({97: 1, 98: 1, 99: 1, 100: 1})
    bits = coder.encode_bits(b"abcd")
    with pytest.raises(ValueError):
        coder.decode_bits(bits[:-1])
