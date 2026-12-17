"""Tests for vacuum_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from vacuum_filter.vacuum_filter import VacuumFilter


def test_insert_and_contains():
    filt = VacuumFilter(num_buckets=256)
    assert filt.insert("alice") is True
    assert filt.contains("alice")
    assert "alice" in filt
    assert len(filt) == 1


def test_empty_filter_contains_nothing():
    filt = VacuumFilter(num_buckets=64)
    assert len(filt) == 0
    assert filt.load_factor() == 0.0
    assert "nobody" not in filt


def test_no_false_negatives_at_high_load():
    filt = VacuumFilter(num_buckets=1024, bucket_size=4, alt_range=256)
    members = [f"session-{i}" for i in range(3500)]  # ~85% load
    filt.insert_many(members)
    assert all(item in filt for item in members)
    assert filt.stash_size == 0


def test_false_positive_rate_is_low():
    filt = VacuumFilter(num_buckets=1024, fingerprint_bits=12)
    filt.insert_many(f"session-{i}" for i in range(3000))
    false_positives = sum(1 for i in range(20000) if f"expired-{i}" in filt)
    assert false_positives / 20000 < 0.01  # estimate is ~0.2%


def test_delete_removes_item():
    filt = VacuumFilter(num_buckets=256, fingerprint_bits=16)
    filt.insert("to-delete")
    assert filt.delete("to-delete") is True
    assert "to-delete" not in filt
    assert len(filt) == 0


def test_delete_absent_item_returns_false():
    filt = VacuumFilter(num_buckets=256)
    filt.insert("present")
    assert filt.delete("absent-item-xyz") is False
    assert len(filt) == 1


def test_delete_half_keeps_the_rest():
    filt = VacuumFilter(num_buckets=1024)
    members = [f"item-{i}" for i in range(2000)]
    filt.insert_many(members)
    for item in members[:1000]:
        assert filt.delete(item) is True
    assert all(item in filt for item in members[1000:])
    assert len(filt) == 1000


def test_duplicate_inserts_need_duplicate_deletes():
    filt = VacuumFilter(num_buckets=64, fingerprint_bits=16)
    filt.insert("dup")
    filt.insert("dup")
    assert len(filt) == 2
    assert filt.delete("dup") is True
    assert "dup" in filt
    assert filt.delete("dup") is True
    assert "dup" not in filt


def test_int_str_bytes_items_are_distinct():
    filt = VacuumFilter(num_buckets=256, fingerprint_bits=16)
    filt.insert(1)
    filt.insert("1")
    filt.insert(b"1")
    assert len(filt) == 3
    assert 1 in filt and "1" in filt and b"1" in filt
    assert 2 not in filt


def test_alternate_bucket_stays_within_range():
    filt = VacuumFilter(num_buckets=1024, alt_range=64)
    for i in range(500):
        fp, first, second = filt._candidates(f"probe-{i}")
        # Both buckets lie in the same aligned block of alt_range buckets.
        assert first // filt.alt_range == second // filt.alt_range
        assert first != second
        # Alternate computation is its own inverse.
        assert filt._alternate(second, fp) == first


def test_default_alt_range():
    assert VacuumFilter(num_buckets=1024).alt_range == 256
    assert VacuumFilter(num_buckets=64).alt_range == 64


def test_load_factor_capacity_and_estimate():
    filt = VacuumFilter(num_buckets=128, bucket_size=4, fingerprint_bits=12)
    assert filt.capacity == 512
    filt.insert_many(f"x-{i}" for i in range(256))
    assert filt.load_factor() == pytest.approx(0.5)
    assert filt.false_positive_estimate() == pytest.approx(8 / 4096)


def test_overfull_filter_never_loses_items():
    filt = VacuumFilter(num_buckets=16, bucket_size=2, alt_range=16, max_kicks=50)
    members = [f"over-{i}" for i in range(200)]
    filt.insert_many(members)
    assert all(item in filt for item in members)
    assert filt.load_factor() <= 1.0
    assert len(filt) == 200


def test_clear():
    filt = VacuumFilter(num_buckets=64)
    filt.insert_many(["a", "b", "c"])
    filt.clear()
    assert len(filt) == 0
    assert "a" not in filt


def test_insert_many_rejects_single_string():
    with pytest.raises(ValueError):
        VacuumFilter().insert_many("not-a-list-of-items")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_buckets": 100},                    # not a power of two
        {"num_buckets": 2},                      # too small
        {"bucket_size": 0},
        {"fingerprint_bits": 3},
        {"fingerprint_bits": 17},
        {"num_buckets": 64, "alt_range": 128},   # range larger than table
        {"num_buckets": 64, "alt_range": 24},    # not a power of two
        {"alt_range": 1},
        {"max_kicks": 0},
        {"seed": -1},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        VacuumFilter(**kwargs)


@pytest.mark.parametrize("bad_item", [None, 1.5, True, "", b"", ["x"]])
def test_invalid_items(bad_item):
    filt = VacuumFilter()
    with pytest.raises(ValueError):
        filt.insert(bad_item)
    with pytest.raises(ValueError):
        filt.contains(bad_item)
