import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from counting_bloom_filter.counting_bloom_filter import CountingBloomFilter


def test_invalid_parameters_raise():
    with pytest.raises(ValueError, match="capacity"):
        CountingBloomFilter(capacity=0)
    with pytest.raises(ValueError, match="capacity"):
        CountingBloomFilter(capacity=10.5)
    with pytest.raises(ValueError, match="error_rate"):
        CountingBloomFilter(error_rate=0)
    with pytest.raises(ValueError, match="error_rate"):
        CountingBloomFilter(error_rate=1)
    with pytest.raises(ValueError, match="error_rate"):
        CountingBloomFilter(error_rate=1.5)


def test_sizing_follows_capacity_and_error_rate():
    small = CountingBloomFilter(capacity=100, error_rate=0.01)
    large = CountingBloomFilter(capacity=10000, error_rate=0.01)
    strict = CountingBloomFilter(capacity=10000, error_rate=0.0001)
    assert large.size > small.size
    assert strict.size > large.size
    assert large.num_hashes >= 1


def test_no_false_negatives():
    bloom = CountingBloomFilter(capacity=1000, error_rate=0.01)
    items = [f"item-{i}" for i in range(1000)]
    for item in items:
        bloom.add(item)
    assert all(item in bloom for item in items)
    assert len(bloom) == 1000


def test_absent_item_usually_not_present():
    bloom = CountingBloomFilter(capacity=1000, error_rate=0.01)
    for i in range(1000):
        bloom.add(f"in-{i}")
    false_positives = sum(1 for i in range(5000) if f"out-{i}" in bloom)
    # ~1% of 5000 = 50 expected; generous upper bound.
    assert false_positives < 150


def test_empty_filter_contains_nothing():
    bloom = CountingBloomFilter()
    assert "anything" not in bloom
    assert bloom.count_estimate("anything") == 0
    assert len(bloom) == 0
    assert bloom.false_positive_rate() == 0.0
    assert bloom.fill_ratio == 0.0


def test_count_estimate_tracks_multiplicity():
    bloom = CountingBloomFilter(capacity=1000)
    bloom.add("apple", count=3)
    bloom.add("banana")
    assert bloom.count_estimate("apple") >= 3
    assert bloom.count_estimate("banana") >= 1
    assert len(bloom) == 4


def test_remove_decrements_and_eventually_removes():
    bloom = CountingBloomFilter(capacity=1000)
    bloom.add("apple", count=2)
    bloom.remove("apple")
    assert "apple" in bloom
    assert bloom.count_estimate("apple") >= 1
    bloom.remove("apple")
    assert "apple" not in bloom
    assert len(bloom) == 0


def test_remove_absent_item_raises():
    bloom = CountingBloomFilter(capacity=1000)
    bloom.add("present")
    with pytest.raises(ValueError, match="cannot remove"):
        bloom.remove("definitely-absent-item-xyz")
    with pytest.raises(ValueError, match="cannot remove"):
        bloom.remove("present", count=5)


def test_invalid_count_raises():
    bloom = CountingBloomFilter()
    with pytest.raises(ValueError, match="count"):
        bloom.add("x", count=0)
    with pytest.raises(ValueError, match="count"):
        bloom.add("x", count=-1)
    with pytest.raises(ValueError, match="count"):
        bloom.remove("x", count=1.5)


def test_item_types():
    bloom = CountingBloomFilter(capacity=100)
    bloom.add("text")
    bloom.add(b"bytes")
    bloom.add(12345)
    assert "text" in bloom
    assert b"bytes" in bloom
    assert 12345 in bloom
    with pytest.raises(ValueError, match="None"):
        bloom.add(None)
    with pytest.raises(ValueError, match="str, bytes, or int"):
        bloom.add(1.5)


def test_false_positive_rate_grows_with_fill():
    bloom = CountingBloomFilter(capacity=100, error_rate=0.01)
    empty_rate = bloom.false_positive_rate()
    for i in range(100):
        bloom.add(f"item-{i}")
    filled_rate = bloom.false_positive_rate()
    assert empty_rate == 0.0
    assert 0 < filled_rate < 0.1
    assert 0 < bloom.fill_ratio < 1


def test_removing_one_item_keeps_others():
    bloom = CountingBloomFilter(capacity=1000)
    items = [f"keep-{i}" for i in range(500)]
    for item in items:
        bloom.add(item)
    bloom.add("drop-me")
    bloom.remove("drop-me")
    assert all(item in bloom for item in items)
    assert len(bloom) == 500


def test_deterministic_membership():
    first = CountingBloomFilter(capacity=100)
    second = CountingBloomFilter(capacity=100)
    for i in range(50):
        first.add(f"x-{i}")
        second.add(f"x-{i}")
    probes = [f"x-{i}" for i in range(100)]
    assert [p in first for p in probes] == [p in second for p in probes]
