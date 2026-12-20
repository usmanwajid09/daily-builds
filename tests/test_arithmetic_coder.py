"""Tests for arithmetic_coder."""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from arithmetic_coder.arithmetic_coder import ArithmeticCoder


def roundtrip(data, fit_data=None):
    coder = ArithmeticCoder().fit(fit_data if fit_data is not None else data)
    return coder.decode(coder.encode(data))


def test_roundtrip_text():
    data = b"the quick brown fox jumps over the lazy dog" * 30
    assert roundtrip(data) == data


def test_roundtrip_single_symbol():
    assert roundtrip(b"a" * 5000) == b"a" * 5000


def test_roundtrip_single_byte():
    assert roundtrip(b"x") == b"x"


def test_roundtrip_empty_with_fitted_model():
    coder = ArithmeticCoder().fit(b"abc")
    assert coder.decode(coder.encode(b"")) == b""


def test_roundtrip_all_byte_values():
    data = bytes(range(256)) * 8
    assert roundtrip(data) == data


def test_roundtrip_random_uniform():
    rng = random.Random(11)
    data = bytes(rng.randrange(256) for _ in range(3000))
    assert roundtrip(data) == data


def test_roundtrip_random_skewed():
    rng = random.Random(7)
    data = bytes(rng.choices(range(10), weights=[50, 20, 10, 5, 5, 4, 3, 1, 1, 1],
                             k=8000))
    assert roundtrip(data) == data


def test_skewed_beats_one_bit_per_symbol():
    rng = random.Random(7)
    data = bytes(rng.choices([97, 98], weights=[95, 5], k=20_000))
    coder = ArithmeticCoder().fit(data)
    packed = coder.encode(data)
    assert 8 * len(packed) / len(data) < 0.5  # Huffman would need 1.0
    assert coder.decode(packed) == data


def test_near_entropy_on_text():
    data = b"arithmetic coding squeezes text near its entropy limit " * 100
    coder = ArithmeticCoder().fit(data)
    packed = coder.encode(data)
    bits_per_symbol = 8 * len(packed) / len(data)
    assert coder.entropy() - 0.05 < bits_per_symbol < coder.entropy() + 0.1


def test_encode_with_separate_fit_data():
    coder = ArithmeticCoder().fit(b"abcdef" * 100)
    packed = coder.encode(b"fedcba" * 50)
    assert coder.decode(packed) == b"fedcba" * 50


def test_explicit_frequencies():
    coder = ArithmeticCoder({97: 90, 98: 10})
    data = b"a" * 90 + b"b" * 10
    assert coder.decode(coder.encode(data)) == data


def test_large_counts_scaled():
    coder = ArithmeticCoder({97: 10 ** 9, 98: 10 ** 6, 99: 1})
    data = b"a" * 1000 + b"b" * 10 + b"c"
    assert coder.decode(coder.encode(data)) == data


def test_validation():
    with pytest.raises(ValueError):
        ArithmeticCoder().fit(b"")
    with pytest.raises(ValueError):
        ArithmeticCoder().fit("text")
    with pytest.raises(ValueError):
        ArithmeticCoder({})
    with pytest.raises(ValueError):
        ArithmeticCoder({97: 0})
    with pytest.raises(ValueError):
        ArithmeticCoder({256: 5})       # 256 is the reserved EOF symbol
    coder = ArithmeticCoder().fit(b"abc")
    with pytest.raises(ValueError):
        coder.encode(b"abcd")           # 'd' not in model
    with pytest.raises(ValueError):
        ArithmeticCoder().encode(b"a")  # not fitted
    with pytest.raises(ValueError):
        coder.decode(b"")
    with pytest.raises(ValueError):
        coder.decode(b"\x00", max_symbols=0)


def test_max_symbols_guard():
    coder = ArithmeticCoder().fit(b"ab")
    packed = coder.encode(b"a" * 1000)
    with pytest.raises(ValueError):
        coder.decode(packed, max_symbols=10)


def test_entropy():
    coder = ArithmeticCoder({i: 1 for i in range(8)})
    assert coder.entropy() == pytest.approx(3.0)
