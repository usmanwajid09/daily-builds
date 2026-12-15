import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from hyperloglog_counter.hyperloglog_counter import HyperLogLog


def test_invalid_p_raises():
    with pytest.raises(ValueError, match="between 4 and 18"):
        HyperLogLog(p=3)
    with pytest.raises(ValueError, match="between 4 and 18"):
        HyperLogLog(p=19)
    with pytest.raises(ValueError, match="integer"):
        HyperLogLog(p=12.0)


def test_empty_estimate_is_zero():
    hll = HyperLogLog(p=12)
    assert hll.estimate() == 0.0
    assert hll.count() == 0
    assert len(hll.registers) == 4096
    assert all(r == 0 for r in hll.registers)


def test_small_cardinality_is_accurate():
    hll = HyperLogLog(p=12)
    hll.add_many(f"item-{i}" for i in range(10))
    assert hll.estimate() == pytest.approx(10, abs=1.5)
    hll = HyperLogLog(p=12)
    hll.add_many(f"item-{i}" for i in range(100))
    assert hll.estimate() == pytest.approx(100, rel=0.05)


def test_medium_cardinality_within_error():
    hll = HyperLogLog(p=12)
    hll.add_many(f"user-{i}" for i in range(10_000))
    assert hll.estimate() == pytest.approx(10_000, rel=0.05)


def test_large_cardinality_within_error():
    hll = HyperLogLog(p=14)
    hll.add_many(f"user-{i}" for i in range(100_000))
    assert hll.estimate() == pytest.approx(100_000, rel=0.04)


def test_duplicates_do_not_change_estimate():
    hll = HyperLogLog(p=12)
    hll.add_many(f"item-{i}" for i in range(1000))
    before = hll.estimate()
    for _ in range(5):
        hll.add_many(f"item-{i}" for i in range(1000))
    assert hll.estimate() == before


def test_single_item_repeated():
    hll = HyperLogLog(p=12)
    for _ in range(1000):
        hll.add("only-one")
    assert hll.estimate() == pytest.approx(1, abs=0.1)


def test_merge_matches_single_counter():
    left, right, combined = HyperLogLog(p=12), HyperLogLog(p=12), HyperLogLog(p=12)
    left.add_many(f"u-{i}" for i in range(5000))
    right.add_many(f"u-{i}" for i in range(2500, 7500))
    combined.add_many(f"u-{i}" for i in range(7500))
    left.merge(right)
    assert left.registers == combined.registers
    assert left.estimate() == pytest.approx(7500, rel=0.05)


def test_merge_mismatched_p_raises():
    with pytest.raises(ValueError, match="cannot merge"):
        HyperLogLog(p=10).merge(HyperLogLog(p=12))
    with pytest.raises(ValueError, match="HyperLogLog"):
        HyperLogLog(p=10).merge([1, 2, 3])


def test_standard_error_shrinks_with_p():
    assert HyperLogLog(p=10).standard_error > HyperLogLog(p=14).standard_error
    assert HyperLogLog(p=12).standard_error == pytest.approx(1.04 / 64)


def test_item_types_and_validation():
    hll = HyperLogLog(p=10)
    hll.add("text")
    hll.add(b"bytes")
    hll.add(42)
    assert hll.estimate() == pytest.approx(3, abs=0.5)
    with pytest.raises(ValueError, match="None"):
        hll.add(None)
    with pytest.raises(ValueError, match="str, bytes, or int"):
        hll.add(1.5)


def test_registers_are_a_copy():
    hll = HyperLogLog(p=8)
    hll.add("x")
    snapshot = hll.registers
    snapshot[0] = 99
    assert hll.registers[0] != 99


def test_estimate_grows_with_more_distinct_items():
    estimates = []
    hll = HyperLogLog(p=12)
    for block in range(5):
        hll.add_many(f"b{block}-{i}" for i in range(2000))
        estimates.append(hll.estimate())
    assert estimates == sorted(estimates)
    assert estimates[-1] == pytest.approx(10_000, rel=0.05)


def test_add_many_rejects_non_iterable():
    with pytest.raises(ValueError, match="iterable"):
        HyperLogLog().add_many(42)
