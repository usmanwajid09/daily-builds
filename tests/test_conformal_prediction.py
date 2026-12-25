"""Tests for conformal_prediction."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from conformal_prediction.conformal_prediction import (
    ConformalRegressor, conformal_quantile)


def test_quantile_basic():
    assert conformal_quantile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.1) == 10


def test_quantile_medianish():
    # n=9, alpha=0.5 -> rank ceil(10*0.5)=5 -> 5th smallest
    assert conformal_quantile(list(range(1, 10)), 0.5) == 5


def test_quantile_inf_when_too_few():
    assert conformal_quantile([1.0], 0.01) == float("inf")


def test_quantile_validation():
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)
    with pytest.raises(ValueError):
        conformal_quantile([1, -1], 0.1)
    with pytest.raises(ValueError):
        conformal_quantile([1, 2], 1.5)
    with pytest.raises(ValueError):
        conformal_quantile([1, float("nan")], 0.1)


def test_alpha_validation():
    with pytest.raises(ValueError):
        ConformalRegressor(alpha=0)
    with pytest.raises(ValueError):
        ConformalRegressor(alpha=1)


def test_calibrate_and_interval():
    m = ConformalRegressor(0.1).calibrate([10] * 20, [9] * 20)
    assert m.qhat_ == 1.0 and m.width == 2.0 and m.n_calibration_ == 20
    lo, hi = m.predict_interval([5.0, 6.0])
    assert list(lo) == [4.0, 5.0] and list(hi) == [6.0, 7.0]


def test_uncalibrated_raises():
    with pytest.raises(RuntimeError):
        ConformalRegressor().predict_interval([1.0])


def test_calibrate_validation():
    with pytest.raises(ValueError):
        ConformalRegressor().calibrate([1, 2], [1])
    with pytest.raises(ValueError):
        ConformalRegressor().calibrate([], [])


def test_coverage_perfect_and_zero():
    m = ConformalRegressor(0.5).calibrate(list(range(20)), list(range(20)))
    assert m.coverage([1, 2], [1, 2]) == 1.0
    assert m.coverage([100], [0]) == 0.0


def test_empirical_coverage_near_target():
    rng = np.random.default_rng(3)
    y_cal = rng.normal(0, 1, 500)
    y_test = rng.normal(0, 1, 4000)
    m = ConformalRegressor(0.1).calibrate(y_cal, np.zeros(500))
    cov = m.coverage(y_test, np.zeros(4000))
    assert 0.86 <= cov <= 0.95


def test_smaller_alpha_wider():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 300)
    wide = ConformalRegressor(0.05).calibrate(y, np.zeros(300))
    narrow = ConformalRegressor(0.3).calibrate(y, np.zeros(300))
    assert wide.width > narrow.width


def test_mean_width():
    m = ConformalRegressor(0.1).calibrate([0] * 30, [2] * 30)
    assert m.mean_width([0, 10, 20]) == 4.0


def test_predict_validation():
    m = ConformalRegressor(0.1).calibrate([0] * 30, [1] * 30)
    with pytest.raises(ValueError):
        m.predict_interval([])
    with pytest.raises(ValueError):
        m.coverage([1, 2], [1])
