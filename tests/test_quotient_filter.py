"""Tests for quotient_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random

import pytest

from quotient_filter.quotient_filter import QuotientFilter


def test_insert_and_contains():
    filt = QuotientFilter(quotient_bits=8)
    assert filt.insert("alice") is True
    assert filt.contains("alice")
    assert "alice" in filt
    assert len(filt) == 1
    assert filt.capacity == 256


def test_empty_filter_contains_nothing():
    filt = QuotientFilter(quotient_bits=8)
    assert len(filt) == 0
    assert filt.load_factor() == 0.0
    assert "nobody" not in filt


def test_no_false_negatives_at_high_load():
    filt = QuotientFilter(quotient_bits=12, remainder_bits=8)
    members = [f"record-{i}" for i in range(3500)]  # ~85% load
    filt.insert_many(members)
    assert all(item in filt for item in members)


def test_false_positive_rate_is_low():
    filt = QuotientFilter(quotient_bits=12, remainder_bits=8)
    filt.insert_many(f"record-{i}" for i in range(3000))
    false_positives = sum(1 for i in range(20000) if f"missing-{i}" in filt)
    assert false_positives / 20000 < 0.01  # estimate is ~0.29%


def test_delete_removes_item():
    filt = QuotientFilter(quotient_bits=8, remainder_bits=16)
    filt.insert("to-delete")
    assert filt.delete("to-delete") is True
    assert "to-delete" not in filt
    assert len(filt) == 0


def test_delete_absent_item_returns_false():
    filt = QuotientFilter(quotient_bits=8)
    filt.insert("present")
    assert filt.delete("absent-item-xyz") is False
    assert len(filt) == 1


def test_delete_half_keeps_the_rest():
    filt = QuotientFilter(quotient_bits=12)
    members = [f"item-{i}" for i in range(2000)]
    filt.insert_many(members)
    for item in members[:1000]:
        assert filt.delete(item) is True
    assert all(item in filt for item in members[1000:])
    assert len(filt) == 1000


def test_random_insert_delete_matches_set():
    # Backward-shift deletion must never break a probe chain: after any
    # sequence of inserts/deletes, every live item is still found.
    rng = random.Random(42)
    filt = QuotientFilter(quotient_bits=10, remainder_bits=12)
    live = set()
    pool = [f"pool-{i}" for i in range(600)]
    for _ in range(3000):
        item = rng.choice(pool)
        if item in live and rng.random() < 0.5:
            assert filt.delete(item) is True
            live.discard(item)
        elif item not in live:
            filt.insert(item)
            live.add(item)
        assert all(member in filt for member in live)
    assert len(filt) == len(live)


def test_duplicate_inserts_need_duplicate_deletes():
    filt = QuotientFilter(quotient_bits=8, remainder_bits=16)
    filt.insert("dup")
    filt.insert("dup")
    assert len(filt) == 2
    assert filt.delete("dup") is True
    assert "dup" in filt
    assert filt.delete("dup") is True
    assert "dup" not in filt


def test_int_str_bytes_items_are_distinct():
    filt = QuotientFilter(quotient_bits=8, remainder_bits=16)
    filt.insert(1)
    filt.insert("1")
    filt.insert(b"1")
    assert len(filt) == 3
    assert 1 in filt and "1" in filt and b"1" in filt
    assert 2 not in filt


def test_full_filter_refuses_insert():
    filt = QuotientFilter(quotient_bits=4, max_load_factor=0.9)  # 16 slots
    for i in range(14):
        filt.insert(f"fill-{i}")
    with pytest.raises(RuntimeError):
        filt.insert("one-too-many")
    # The refused insert must not corrupt existing entries.
    assert all(f"fill-{i}" in filt for i in range(14))


def test_load_factor_and_estimate():
    filt = QuotientFilter(quotient_bits=10, remainder_bits=8)
    filt.insert_many(f"x-{i}" for i in range(512))
    assert filt.load_factor() == pytest.approx(0.5)
    assert filt.false_positive_estimate() == pytest.approx(0.5 / 256)


def test_clear():
    filt = QuotientFilter(quotient_bits=8)
    filt.insert_many(["a", "b", "c"])
    filt.clear()
    assert len(filt) == 0
    assert "a" not in filt
    filt.insert("a")  # usable again after clear
    assert "a" in filt


def test_insert_many_rejects_single_string():
    with pytest.raises(ValueError):
        QuotientFilter().insert_many("not-a-list-of-items")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quotient_bits": 3},
        {"quotient_bits": 25},
        {"remainder_bits": 3},
        {"remainder_bits": 25},
        {"max_load_factor": 0.05},
        {"max_load_factor": 1.0},
        {"seed": -1},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        QuotientFilter(**kwargs)


@pytest.mark.parametrize("bad_item", [None, 1.5, True, "", b"", ["x"]])
def test_invalid_items(bad_item):
    filt = QuotientFilter()
    with pytest.raises(ValueError):
        filt.insert(bad_item)
    with pytest.raises(ValueError):
        filt.contains(bad_item)
