"""Tests for binary_fuse_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from binary_fuse_filter.binary_fuse_filter import BinaryFuseFilter


def test_no_false_negatives_ints():
    filt = BinaryFuseFilter(range(2000))
    assert all(i in filt for i in range(2000))


def test_no_false_negatives_strings():
    keys = [f"user-{i}" for i in range(1000)]
    filt = BinaryFuseFilter(keys, fingerprint_bits=12)
    assert all(k in filt for k in keys)


def test_no_false_negatives_bytes_and_mixed():
    keys = [b"\x00\x01", "text", 42, -7]
    filt = BinaryFuseFilter(keys)
    assert all(k in filt for k in keys)


def test_low_false_positive_rate():
    filt = BinaryFuseFilter(range(2000), fingerprint_bits=12)
    false_positives = sum(i in filt for i in range(100_000, 120_000))
    # Expected ~20000 / 4096 ~= 5; allow generous headroom.
    assert false_positives < 40


def test_empty_filter():
    filt = BinaryFuseFilter([])
    assert len(filt) == 0
    assert "anything" not in filt
    assert filt.bits_per_item == 0.0


def test_single_item():
    filt = BinaryFuseFilter(["only"])
    assert "only" in filt
    assert len(filt) == 1


def test_duplicates_ignored():
    filt = BinaryFuseFilter(["a", "a", "b", "a"])
    assert len(filt) == 2
    assert "a" in filt and "b" in filt


def test_len_and_contains_method():
    filt = BinaryFuseFilter(range(100))
    assert len(filt) == 100
    assert filt.contains(50)
    assert filt.size >= 100


def test_bits_per_item_reasonable():
    filt = BinaryFuseFilter(range(5000), fingerprint_bits=8)
    # Binary fuse should be well under 1.35 slots/key at this size.
    assert 8.0 < filt.bits_per_item < 11.0


def test_segment_structure():
    filt = BinaryFuseFilter(range(5000))
    assert filt.num_segments >= 3
    assert filt.size == filt.num_segments * filt.segment_length
    # Segment length is a power of two.
    assert filt.segment_length & (filt.segment_length - 1) == 0


def test_expected_false_positive_rate():
    filt = BinaryFuseFilter(range(10), fingerprint_bits=10)
    assert filt.expected_false_positive_rate == pytest.approx(2 ** -10)


def test_larger_fingerprint_fewer_false_positives():
    keys = range(1000)
    probes = range(50_000, 70_000)
    coarse = BinaryFuseFilter(keys, fingerprint_bits=4)
    fine = BinaryFuseFilter(keys, fingerprint_bits=16)
    assert sum(p in fine for p in probes) < sum(p in coarse for p in probes)


def test_invalid_fingerprint_bits_value():
    with pytest.raises(ValueError):
        BinaryFuseFilter([1], fingerprint_bits=3)
    with pytest.raises(ValueError):
        BinaryFuseFilter([1], fingerprint_bits=33)


def test_invalid_fingerprint_bits_type():
    with pytest.raises(TypeError):
        BinaryFuseFilter([1], fingerprint_bits="8")


def test_invalid_item_types():
    with pytest.raises(TypeError):
        BinaryFuseFilter([1.5])
    with pytest.raises(TypeError):
        BinaryFuseFilter([True])
    filt = BinaryFuseFilter([1, 2, 3])
    with pytest.raises(TypeError):
        _ = None in filt


def test_empty_string_item_rejected():
    with pytest.raises(ValueError):
        BinaryFuseFilter([""])
    with pytest.raises(ValueError):
        BinaryFuseFilter([b""])


def test_string_items_argument_rejected():
    with pytest.raises(TypeError):
        BinaryFuseFilter("abc")


def test_repr_mentions_size():
    filt = BinaryFuseFilter(range(100))
    assert "BinaryFuseFilter" in repr(filt)
    assert "n=100" in repr(filt)
