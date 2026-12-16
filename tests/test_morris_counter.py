"""Tests for morris_counter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import statistics

import pytest

from morris_counter.morris_counter import (
    MorrisCounter,
    MorrisPlusCounter,
    MorrisPlusPlusCounter,
)


def test_zero_count_estimate_is_zero():
    assert MorrisCounter(seed=1).estimate() == 0.0
    assert MorrisPlusCounter(m=5, seed=1).estimate() == 0.0
    assert MorrisPlusPlusCounter(s=3, t=3, seed=1).estimate() == 0.0


def test_first_increment_always_counts():
    # P(increment | X=0) = a^0 = 1, so estimate after 1 event is exactly 1.
    counter = MorrisCounter(seed=99).increment()
    assert counter.state == 1
    assert counter.estimate() == 1.0


def test_state_grows_logarithmically():
    counter = MorrisCounter(seed=1).increment(100_000)
    assert abs(counter.state - math.log2(100_000)) <= 4


def test_single_estimate_right_order_of_magnitude():
    counter = MorrisCounter(seed=1).increment(100_000)
    assert 10_000 < counter.estimate() < 1_000_000


def test_morris_plus_accurate():
    counter = MorrisPlusCounter(m=200, seed=2).increment(50_000)
    assert abs(counter.estimate() - 50_000) / 50_000 < 0.15


def test_morris_plus_plus_accurate():
    counter = MorrisPlusPlusCounter(s=30, t=21, seed=3).increment(50_000)
    assert abs(counter.estimate() - 50_000) / 50_000 < 0.15


def test_morris_plus_plus_is_median_of_groups():
    counter = MorrisPlusPlusCounter(s=5, t=7, seed=4).increment(1000)
    assert counter.estimate() == statistics.median(counter.group_estimates())
    assert counter.num_counters == 35


def test_averaging_reduces_spread():
    # Mean of many Morris+ estimates over seeds sits closer to n than
    # a typical single Morris estimate (unbiasedness check).
    plus_estimates = [
        MorrisPlusCounter(m=100, seed=s).increment(20_000).estimate()
        for s in range(10)
    ]
    assert abs(statistics.fmean(plus_estimates) - 20_000) / 20_000 < 0.1


def test_smaller_base_more_accurate():
    # base -> 1 shrinks variance: estimate should be tight.
    counter = MorrisPlusCounter(m=50, base=1.05, seed=5).increment(10_000)
    assert abs(counter.estimate() - 10_000) / 10_000 < 0.1


def test_deterministic_with_seed():
    a = MorrisPlusCounter(m=20, seed=42).increment(5000)
    b = MorrisPlusCounter(m=20, seed=42).increment(5000)
    assert a.states() == b.states()
    assert a.estimate() == b.estimate()


def test_reset():
    counter = MorrisCounter(seed=1).increment(1000)
    counter.reset()
    assert counter.state == 0
    assert counter.estimate() == 0.0


def test_bad_base_rejected():
    for bad in (1, 0.5, -2, "2", float("inf")):
        with pytest.raises(ValueError):
            MorrisCounter(base=bad)


def test_bad_counts_and_sizes_rejected():
    counter = MorrisCounter(seed=1)
    for bad in (0, -5, 2.5, "3"):
        with pytest.raises(ValueError):
            counter.increment(bad)
    with pytest.raises(ValueError):
        MorrisPlusCounter(m=0)
    with pytest.raises(ValueError):
        MorrisPlusPlusCounter(s=0)
    with pytest.raises(ValueError):
        MorrisPlusPlusCounter(t=-1)
