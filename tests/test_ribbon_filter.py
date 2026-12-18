"""Tests for ribbon_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from ribbon_filter.ribbon_filter import RibbonFilter


def test_no_false_negatives_ints():
    filt = RibbonFilter(range(2000))
    assert all(i in filt for i in range(2000))


def test_no_false_negatives_strings():
    keys = [f"user-{i}" for i in range(1000)]
    filt = RibbonFilter(keys, fingerprint_bits=12)
    assert all(k in filt for k in keys)


def test_no_false_negatives_mixed_types():
    keys = [b"\x00\x01", "text", 42, -7]
    filt = RibbonFilter(keys)
    assert all(k in filt for k in keys)


def test_low_false_positive_rate():
    filt = RibbonFilter(range(2000), fingerprint_bits=12)
    false_positives = sum(i in filt for i in range(100_000, 120_000))
    assert false_positives < 40  # expected ~5


def test_empty_filter():
    filt = RibbonFilter([])
    assert len(filt) == 0
    assert "anything" not in filt
    assert filt.bits_per_item == 0.0


def test_single_item():
    filt = RibbonFilter(["only"])
    assert "only" in filt
    assert len(filt) == 1


def test_duplicates_ignored():
    filt = RibbonFilter(["a", "a", "b", "a"])
    assert len(filt) == 2
    assert "a" in filt and "b" in filt


def test_bits_per_item_close_to_fingerprint_bits():
    filt = RibbonFilter(range(5000), fingerprint_bits=8, overhead=0.10)
    assert 8.0 < filt.bits_per_item < 9.2


def test_small_overhead_still_works():
    filt = RibbonFilter(range(3000), fingerprint_bits=8, overhead=0.02)
    assert all(i in filt for i in range(3000))
    assert filt.bits_per_item < 8.6


def test_narrower_width_works():
    filt = RibbonFilter(range(1000), width=16, overhead=0.25)
    assert all(i in filt for i in range(1000))
    assert filt.width == 16


def test_contains_method_and_len():
    filt = RibbonFilter(range(100))
    assert len(filt) == 100
    assert filt.contains(50)


def test_expected_false_positive_rate():
    filt = RibbonFilter(range(10), fingerprint_bits=10)
    assert filt.expected_false_positive_rate == pytest.approx(2 ** -10)


def test_invalid_fingerprint_bits():
    with pytest.raises(ValueError):
        RibbonFilter([1], fingerprint_bits=3)
    with pytest.raises(TypeError):
        RibbonFilter([1], fingerprint_bits=8.0)


def test_invalid_width():
    with pytest.raises(ValueError):
        RibbonFilter([1], width=7)
    with pytest.raises(ValueError):
        RibbonFilter([1], width=65)
    with pytest.raises(TypeError):
        RibbonFilter([1], width="64")


def test_invalid_overhead():
    with pytest.raises(ValueError):
        RibbonFilter([1], overhead=0)
    with pytest.raises(ValueError):
        RibbonFilter([1], overhead=1.5)
    with pytest.raises(TypeError):
        RibbonFilter([1], overhead="0.1")


def test_invalid_item_types():
    with pytest.raises(TypeError):
        RibbonFilter([1.5])
    with pytest.raises(TypeError):
        RibbonFilter([True])
    filt = RibbonFilter([1, 2, 3])
    with pytest.raises(TypeError):
        _ = None in filt


def test_empty_string_item_rejected():
    with pytest.raises(ValueError):
        RibbonFilter([""])


def test_string_items_argument_rejected():
    with pytest.raises(TypeError):
        RibbonFilter("abc")
