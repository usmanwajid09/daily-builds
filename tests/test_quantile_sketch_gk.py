"""Tests for quantile_sketch_gk."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random

import pytest

from quantile_sketch_gk.quantile_sketch_gk import QuantileSketchGK


def _sketch(n=5000, epsilon=0.01, seed=7):
    data = list(range(n))
    random.Random(seed).shuffle(data)
    return QuantileSketchGK(epsilon=epsilon).insert_many(data), sorted(data)


def _rank_error(sketch, exact, phi):
    approx = sketch.quantile(phi)
    true_rank = exact.index(int(approx)) + 1
    return abs(true_rank - phi * len(exact))


def test_median_within_epsilon():
    sketch, exact = _sketch()
    assert _rank_error(sketch, exact, 0.5) <= 0.01 * len(exact) + 5


def test_quartiles_within_epsilon():
    sketch, exact = _sketch()
    for phi in (0.25, 0.75, 0.9):
        assert _rank_error(sketch, exact, phi) <= 0.01 * len(exact) + 5


def test_min_max_exact():
    sketch, exact = _sketch()
    assert sketch.min_value() == exact[0]
    assert sketch.max_value() == exact[-1]
    assert sketch.quantile(0.0) == exact[0]
    assert sketch.quantile(1.0) == exact[-1]


def test_summary_is_sublinear():
    sketch, exact = _sketch(n=20000)
    assert sketch.summary_size < len(exact) // 10


def test_count_tracks_inserts():
    sketch = QuantileSketchGK(0.05)
    sketch.insert_many([3, 1, 4, 1, 5])
    assert sketch.count == 5
    assert sketch.median() == 3.0


def test_sorted_stream():
    sketch = QuantileSketchGK(0.01).insert_many(range(3000))
    assert abs(sketch.median() - 1500) <= 0.01 * 3000 + 5


def test_reverse_sorted_stream():
    sketch = QuantileSketchGK(0.01).insert_many(range(3000, 0, -1))
    assert abs(sketch.median() - 1500) <= 0.01 * 3000 + 5


def test_tuples_sorted_and_g_sums_to_n():
    sketch, _ = _sketch(n=2000)
    tuples = sketch.tuples()
    assert [t[0] for t in tuples] == sorted(t[0] for t in tuples)
    assert sum(t[1] for t in tuples) == 2000


def test_estimate_rank():
    sketch, _ = _sketch()
    assert abs(sketch.estimate_rank(2500) - 2501) <= 0.02 * 5000
    assert sketch.estimate_rank(-10) == 0


def test_smaller_epsilon_keeps_more_tuples():
    coarse, _ = _sketch(epsilon=0.05)
    fine, _ = _sketch(epsilon=0.002)
    assert fine.summary_size > coarse.summary_size


def test_bad_epsilon_rejected():
    for bad in (0, -0.1, 0.5, 1, "x", float("nan")):
        with pytest.raises(ValueError):
            QuantileSketchGK(bad)


def test_bad_values_rejected():
    sketch = QuantileSketchGK(0.01)
    for bad in ("5", None, float("inf"), float("nan"), True):
        with pytest.raises(ValueError):
            sketch.insert(bad)


def test_bad_phi_and_empty_rejected():
    sketch = QuantileSketchGK(0.01)
    with pytest.raises(ValueError):
        sketch.quantile(0.5)
    sketch.insert(1.0)
    for bad in (-0.1, 1.1, "x"):
        with pytest.raises(ValueError):
            sketch.quantile(bad)


def test_insert_many_rejects_string():
    with pytest.raises(ValueError):
        QuantileSketchGK(0.01).insert_many("12345")
