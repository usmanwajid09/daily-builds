"""Tests for hyperloglog."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from hyperloglog.hyperloglog import HyperLogLog


def test_empty_estimate_zero():
    hll = HyperLogLog(precision=12)
    assert hll.estimate() == 0.0
    assert hll.total == 0
    assert hll.m == 4096


def test_single_item():
    hll = HyperLogLog(precision=12)
    hll.add("only")
    assert hll.estimate() == pytest.approx(1.0, abs=0.1)


def test_duplicates_do_not_inflate():
    hll = HyperLogLog(precision=12)
    for _ in range(10_000):
        hll.add("same")
    assert hll.estimate() == pytest.approx(1.0, abs=0.1)
    assert hll.total == 10_000


def test_small_cardinality_accurate():
    hll = HyperLogLog(precision=14, seed=7)
    hll.add_many(f"user_{i}" for i in range(100))
    assert hll.estimate() == pytest.approx(100, rel=0.05)


def test_medium_cardinality_accurate():
    hll = HyperLogLog(precision=14, seed=7)
    hll.add_many(f"user_{i}" for i in range(10_000))
    assert hll.estimate() == pytest.approx(10_000, rel=0.03)


def test_large_cardinality_accurate():
    hll = HyperLogLog(precision=14, seed=7)
    hll.add_many(f"user_{i}" for i in range(200_000))
    assert hll.estimate() == pytest.approx(200_000, rel=0.03)


def test_duplicates_mixed_in():
    hll = HyperLogLog(precision=14, seed=1)
    for i in range(5_000):
        hll.add(f"id_{i}")
        hll.add(f"id_{i}")  # duplicate
    assert hll.estimate() == pytest.approx(5_000, rel=0.03)
    assert hll.total == 10_000


def test_higher_precision_more_registers_less_error():
    small = HyperLogLog(precision=8)
    big = HyperLogLog(precision=16)
    assert big.m > small.m
    assert big.relative_error < small.relative_error
    assert big.relative_error == pytest.approx(1.04 / 256)


def test_merge_union():
    left = HyperLogLog(precision=12)
    right = HyperLogLog(precision=12)
    left.add_many(f"a_{i}" for i in range(5_000))
    right.add_many(f"a_{i}" for i in range(2_500, 7_500))
    left.merge(right)
    assert left.estimate() == pytest.approx(7_500, rel=0.04)
    assert left.total == 10_000


def test_merge_mismatch_rejected():
    hll = HyperLogLog(precision=12, seed=0)
    with pytest.raises(ValueError):
        hll.merge(HyperLogLog(precision=13, seed=0))
    with pytest.raises(ValueError):
        hll.merge(HyperLogLog(precision=12, seed=1))
    with pytest.raises(ValueError):
        hll.merge("not a sketch")


def test_registers_copy_is_isolated():
    hll = HyperLogLog(precision=10)
    hll.add_many(f"x{i}" for i in range(100))
    regs = hll.registers
    regs[:] = 0
    assert hll.estimate() > 50  # internal state untouched


def test_clear():
    hll = HyperLogLog(precision=12)
    hll.add_many(f"x{i}" for i in range(1_000))
    hll.clear()
    assert hll.estimate() == 0.0
    assert hll.total == 0


def test_non_string_items():
    hll = HyperLogLog(precision=12)
    hll.add_many(range(1_000))
    hll.add(b"bytes")
    assert hll.estimate() == pytest.approx(1_001, rel=0.04)


def test_deterministic_same_seed():
    estimates = []
    for _ in range(2):
        hll = HyperLogLog(precision=12, seed=3)
        hll.add_many(f"item_{i}" for i in range(3_000))
        estimates.append(hll.estimate())
    assert estimates[0] == estimates[1]


def test_validation():
    with pytest.raises(ValueError):
        HyperLogLog(precision=3)
    with pytest.raises(ValueError):
        HyperLogLog(precision=19)
    with pytest.raises(ValueError):
        HyperLogLog(precision=12.5)
    with pytest.raises(ValueError):
        HyperLogLog(seed="x")
    hll = HyperLogLog()
    with pytest.raises(ValueError):
        hll.add(None)
    with pytest.raises(ValueError):
        hll.add_many("a string is not an item stream")
    with pytest.raises(ValueError):
        hll.add_many(None)
