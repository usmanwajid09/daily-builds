"""Tests for cuckoo_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from cuckoo_filter.cuckoo_filter import CuckooFilter


def test_insert_and_contains():
    filt = CuckooFilter(num_buckets=256)
    assert filt.insert("alice") is True
    assert filt.contains("alice")
    assert "alice" in filt
    assert len(filt) == 1


def test_empty_filter_contains_nothing():
    filt = CuckooFilter(num_buckets=64)
    assert len(filt) == 0
    assert filt.load_factor() == 0.0
    assert "nobody" not in filt


def test_no_false_negatives_at_high_load():
    filt = CuckooFilter(num_buckets=1024, bucket_size=4)
    members = [f"user-{i}" for i in range(3500)]  # ~85% load
    filt.insert_many(members)
    assert all(item in filt for item in members)
    assert filt.stash_size == 0


def test_false_positive_rate_is_low():
    filt = CuckooFilter(num_buckets=1024, fingerprint_bits=12)
    filt.insert_many(f"user-{i}" for i in range(3000))
    false_positives = sum(1 for i in range(20000) if f"ghost-{i}" in filt)
    assert false_positives / 20000 < 0.01  # estimate is ~0.2%


def test_delete_removes_item():
    filt = CuckooFilter(num_buckets=256, fingerprint_bits=16)
    filt.insert("to-delete")
    assert filt.delete("to-delete") is True
    assert "to-delete" not in filt
    assert len(filt) == 0


def test_delete_absent_item_returns_false():
    filt = CuckooFilter(num_buckets=256)
    filt.insert("present")
    assert filt.delete("absent-item-xyz") is False
    assert len(filt) == 1


def test_delete_half_keeps_the_rest():
    filt = CuckooFilter(num_buckets=1024)
    members = [f"item-{i}" for i in range(2000)]
    filt.insert_many(members)
    for item in members[:1000]:
        assert filt.delete(item) is True
    assert all(item in filt for item in members[1000:])
    assert len(filt) == 1000


def test_duplicate_inserts_need_duplicate_deletes():
    filt = CuckooFilter(num_buckets=64, fingerprint_bits=16)
    filt.insert("dup")
    filt.insert("dup")
    assert len(filt) == 2
    assert filt.delete("dup") is True
    assert "dup" in filt
    assert filt.delete("dup") is True
    assert "dup" not in filt


def test_int_str_bytes_items_are_distinct():
    filt = CuckooFilter(num_buckets=256, fingerprint_bits=16)
    filt.insert(1)
    filt.insert("1")
    filt.insert(b"1")
    assert len(filt) == 3
    assert 1 in filt and "1" in filt and b"1" in filt
    assert 2 not in filt


def test_load_factor_and_capacity():
    filt = CuckooFilter(num_buckets=128, bucket_size=4)
    assert filt.capacity == 512
    filt.insert_many(f"x-{i}" for i in range(256))
    assert filt.load_factor() == pytest.approx(0.5)


def test_false_positive_estimate_formula():
    filt = CuckooFilter(bucket_size=4, fingerprint_bits=12)
    assert filt.false_positive_estimate() == pytest.approx(8 / 4096)
    finer = CuckooFilter(bucket_size=4, fingerprint_bits=16)
    assert finer.false_positive_estimate() < filt.false_positive_estimate()


def test_overfull_filter_never_loses_items():
    # Far more items than slots: the stash must keep every item findable.
    filt = CuckooFilter(num_buckets=16, bucket_size=2, max_kicks=50)
    members = [f"over-{i}" for i in range(200)]
    filt.insert_many(members)
    assert all(item in filt for item in members)
    assert filt.load_factor() <= 1.0
    assert len(filt) == 200


def test_clear():
    filt = CuckooFilter(num_buckets=64)
    filt.insert_many(["a", "b", "c"])
    filt.clear()
    assert len(filt) == 0
    assert filt.load_factor() == 0.0
    assert "a" not in filt


def test_insert_many_rejects_single_string():
    filt = CuckooFilter()
    with pytest.raises(ValueError):
        filt.insert_many("not-a-list-of-items")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_buckets": 100},        # not a power of two
        {"num_buckets": 2},          # too small
        {"bucket_size": 0},
        {"bucket_size": 99},
        {"fingerprint_bits": 3},
        {"fingerprint_bits": 17},
        {"max_kicks": 0},
        {"seed": -1},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        CuckooFilter(**kwargs)


@pytest.mark.parametrize("bad_item", [None, 1.5, True, "", b"", ["x"]])
def test_invalid_items(bad_item):
    filt = CuckooFilter()
    with pytest.raises(ValueError):
        filt.insert(bad_item)
    with pytest.raises(ValueError):
        filt.contains(bad_item)
