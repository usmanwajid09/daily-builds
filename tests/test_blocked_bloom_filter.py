"""Tests for blocked_bloom_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from blocked_bloom_filter.blocked_bloom_filter import BlockedBloomFilter


def test_insert_and_contains():
    filt = BlockedBloomFilter(num_blocks=64)
    assert filt.insert("alice") is True
    assert filt.contains("alice")
    assert "alice" in filt
    assert len(filt) == 1


def test_empty_filter_contains_nothing():
    filt = BlockedBloomFilter(num_blocks=64)
    assert len(filt) == 0
    assert filt.fill_ratio() == 0.0
    assert filt.false_positive_estimate() == 0.0
    assert "nobody" not in filt


def test_no_false_negatives():
    filt = BlockedBloomFilter.from_capacity(5000, false_positive_rate=0.01)
    members = [f"url-{i}" for i in range(5000)]
    filt.insert_many(members)
    assert all(item in filt for item in members)


def test_false_positive_rate_near_target():
    filt = BlockedBloomFilter.from_capacity(5000, false_positive_rate=0.01)
    filt.insert_many(f"url-{i}" for i in range(5000))
    false_positives = sum(1 for i in range(20000) if f"other-{i}" in filt)
    rate = false_positives / 20000
    # Blocked layout runs slightly above the 1% plain-Bloom target.
    assert 0.002 < rate < 0.03


def test_from_capacity_sizing():
    filt = BlockedBloomFilter.from_capacity(5000, false_positive_rate=0.01)
    assert filt.bits_per_block == 512
    assert filt.num_blocks == 94  # ceil(5000 * 9.585 / 512)
    assert filt.num_hashes == 7
    assert filt.total_bits == 94 * 512


def test_from_capacity_tighter_rate_uses_more_bits():
    loose = BlockedBloomFilter.from_capacity(1000, false_positive_rate=0.05)
    tight = BlockedBloomFilter.from_capacity(1000, false_positive_rate=0.001)
    assert tight.total_bits > loose.total_bits
    assert tight.num_hashes >= loose.num_hashes


def test_all_positions_inside_one_block():
    filt = BlockedBloomFilter(num_blocks=128, bits_per_block=512, num_hashes=7)
    for i in range(200):
        block, positions = filt._block_and_positions(f"item-{i}")
        assert 0 <= block < filt.num_blocks
        assert len(positions) == filt.num_hashes
        assert all(0 <= pos < filt.bits_per_block for pos in positions)


def test_insert_sets_bits_in_exactly_one_block():
    filt = BlockedBloomFilter(num_blocks=64, bits_per_block=512, num_hashes=7)
    filt.insert("lonely")
    non_empty = [b for b in filt._blocks if b != 0]
    assert len(non_empty) == 1
    assert 1 <= filt.bits_set() <= 7


def test_fill_ratio_and_estimate_grow_with_inserts():
    filt = BlockedBloomFilter(num_blocks=16, bits_per_block=512, num_hashes=7)
    filt.insert_many(f"a-{i}" for i in range(100))
    fill_after_100 = filt.fill_ratio()
    estimate_after_100 = filt.false_positive_estimate()
    filt.insert_many(f"b-{i}" for i in range(900))
    assert 0.0 < fill_after_100 < filt.fill_ratio() <= 1.0
    assert filt.false_positive_estimate() > estimate_after_100
    assert filt.false_positive_estimate() == pytest.approx(
        filt.fill_ratio() ** filt.num_hashes
    )


def test_int_str_bytes_items_are_distinct():
    filt = BlockedBloomFilter.from_capacity(100, false_positive_rate=0.001)
    filt.insert(1)
    filt.insert("1")
    filt.insert(b"1")
    assert len(filt) == 3
    assert 1 in filt and "1" in filt and b"1" in filt
    assert 2 not in filt


def test_duplicate_insert_counts_but_stays_present():
    filt = BlockedBloomFilter(num_blocks=64)
    filt.insert("dup")
    bits_after_first = filt.bits_set()
    filt.insert("dup")
    assert len(filt) == 2
    assert filt.bits_set() == bits_after_first  # same bits set again
    assert "dup" in filt


def test_no_delete_api():
    filt = BlockedBloomFilter()
    assert not hasattr(filt, "delete")


def test_clear():
    filt = BlockedBloomFilter(num_blocks=64)
    filt.insert_many(["a", "b", "c"])
    filt.clear()
    assert len(filt) == 0
    assert filt.fill_ratio() == 0.0
    assert "a" not in filt


def test_insert_many_rejects_single_string():
    with pytest.raises(ValueError):
        BlockedBloomFilter().insert_many("not-a-list-of-items")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_blocks": 0},
        {"bits_per_block": 4},
        {"num_hashes": 0},
        {"num_hashes": 33},
        {"bits_per_block": 16, "num_hashes": 17},
        {"seed": -1},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        BlockedBloomFilter(**kwargs)


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((0,), {}),
        ((-5,), {}),
        ((100,), {"false_positive_rate": 0.0}),
        ((100,), {"false_positive_rate": 1.0}),
        ((100,), {"false_positive_rate": 1.5}),
        ((100,), {"bits_per_block": 4}),
    ],
)
def test_invalid_from_capacity(args, kwargs):
    with pytest.raises(ValueError):
        BlockedBloomFilter.from_capacity(*args, **kwargs)


@pytest.mark.parametrize("bad_item", [None, 1.5, True, "", b"", ["x"]])
def test_invalid_items(bad_item):
    filt = BlockedBloomFilter()
    with pytest.raises(ValueError):
        filt.insert(bad_item)
    with pytest.raises(ValueError):
        filt.contains(bad_item)
