"""Tests for xor_filter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from xor_filter.xor_filter import XorFilter


def test_all_members_found():
    members = [f"key-{i}" for i in range(2000)]
    filt = XorFilter(members)
    assert all(item in filt for item in members)
    assert len(filt) == 2000


def test_empty_filter():
    filt = XorFilter([])
    assert len(filt) == 0
    assert "anything" not in filt
    assert filt.bits_per_item() == 0.0


def test_single_item():
    filt = XorFilter(["only"])
    assert "only" in filt
    assert len(filt) == 1


def test_duplicates_are_deduplicated():
    filt = XorFilter(["a", "a", "b", "a", "b"])
    assert len(filt) == 2
    assert "a" in filt and "b" in filt


def test_false_positive_rate_is_low():
    filt = XorFilter([f"key-{i}" for i in range(5000)], fingerprint_bits=8)
    false_positives = sum(1 for i in range(20000) if f"absent-{i}" in filt)
    assert false_positives / 20000 < 0.015  # estimate is ~0.39%


def test_more_fingerprint_bits_fewer_false_positives():
    members = [f"key-{i}" for i in range(3000)]
    coarse = XorFilter(members, fingerprint_bits=8)
    fine = XorFilter(members, fingerprint_bits=16)
    probes = [f"absent-{i}" for i in range(20000)]
    coarse_fp = sum(1 for p in probes if p in coarse)
    fine_fp = sum(1 for p in probes if p in fine)
    assert fine_fp < coarse_fp
    assert fine.false_positive_estimate() == pytest.approx(2.0 ** -16)


def test_bits_per_item_is_compact():
    filt = XorFilter([f"key-{i}" for i in range(5000)], fingerprint_bits=8)
    # ~1.23 slots/key * 8 bits, well under a Bloom filter's ~9.6 bits at 0.4%.
    assert 9.0 < filt.bits_per_item() < 10.5
    assert filt.size >= len(filt)


def test_construction_is_deterministic():
    members = [f"key-{i}" for i in range(1000)]
    first = XorFilter(members, seed=7)
    second = XorFilter(members, seed=7)
    assert first.fingerprints == second.fingerprints
    assert first.seed_used == second.seed_used


def test_seed_retry_eventually_succeeds():
    # Many different starting seeds must all produce a working filter,
    # retrying internally whenever peeling gets stuck.
    members = [f"key-{i}" for i in range(500)]
    for seed in range(20):
        filt = XorFilter(members, seed=seed)
        assert filt.attempts >= 1
        assert filt.seed_used >= seed
        assert all(item in filt for item in members)


def test_int_str_bytes_items():
    filt = XorFilter([1, "1", b"1", 2, "two"])
    assert len(filt) == 5
    assert 1 in filt and "1" in filt and b"1" in filt and "two" in filt
    assert 3 not in filt


def test_large_set():
    members = list(range(20000))
    filt = XorFilter(members, fingerprint_bits=12)
    assert all(item in filt for item in members)
    false_positives = sum(1 for i in range(20000, 40000) if i in filt)
    assert false_positives / 20000 < 0.002


def test_no_delete_or_insert_api():
    filt = XorFilter(["a", "b"])
    assert not hasattr(filt, "delete")
    assert not hasattr(filt, "insert")


def test_single_string_rejected():
    with pytest.raises(ValueError):
        XorFilter("not-a-set-of-items")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fingerprint_bits": 3},
        {"fingerprint_bits": 17},
        {"seed": -1},
        {"max_attempts": 0},
    ],
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        XorFilter(["a"], **kwargs)


@pytest.mark.parametrize("bad_item", [None, 1.5, True, "", b""])
def test_invalid_items(bad_item):
    with pytest.raises(ValueError):
        XorFilter([bad_item])
    filt = XorFilter(["ok"])
    with pytest.raises(ValueError):
        filt.contains(bad_item)
