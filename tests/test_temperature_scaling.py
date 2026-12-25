"""Tests for temperature_scaling (fit quality, ECE, validation)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from temperature_scaling.temperature_scaling import (
    calibrate,
    expected_calibration_error,
    fit_temperature,
    nll,
    softmax,
)


def make_data(scale=3.0, n=2000, classes=5, seed=42):
    rng = np.random.default_rng(seed)
    true_logits = rng.normal(0, 1.5, size=(n, classes))
    probs = softmax(true_logits)
    labels = np.array([rng.choice(classes, p=p) for p in probs])
    return true_logits * scale, labels


def test_softmax_rows_sum_to_one():
    probs = softmax([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    assert probs.shape == (2, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[1], 1 / 3)


def test_softmax_temperature_softens_and_sharpens():
    logits = [[4.0, 0.0]]
    assert softmax(logits, 4.0)[0, 0] < softmax(logits, 1.0)[0, 0]
    assert softmax(logits, 0.5)[0, 0] > softmax(logits, 1.0)[0, 0]
    # Huge T -> uniform; argmax never changes.
    assert np.allclose(softmax(logits, 1e9), 0.5, atol=1e-6)
    for t in (0.1, 1.0, 10.0):
        assert softmax([[1.0, 5.0, 2.0]], t).argmax() == 1


def test_softmax_numerically_stable():
    probs = softmax([[1000.0, 1001.0], [-1000.0, -1001.0]])
    assert np.all(np.isfinite(probs))
    assert probs[0, 1] > probs[0, 0] > 0


def test_nll_known_values():
    # Uniform over 2 classes -> ln 2 per sample.
    assert nll([[0.0, 0.0], [5.0, 5.0]], [0, 1]) == pytest.approx(np.log(2))
    # Confident and right beats confident and wrong.
    assert nll([[10.0, 0.0]], [0]) < 1e-4
    assert nll([[10.0, 0.0]], [1]) > 9.9


def test_fit_recovers_inflation_factor():
    logits, labels = make_data(scale=3.0)
    assert fit_temperature(logits, labels) == pytest.approx(3.0, abs=0.35)


def test_fit_sharpens_underconfident_model():
    logits, labels = make_data(scale=0.4)
    assert fit_temperature(logits, labels) == pytest.approx(0.4, abs=0.1)


def test_fit_temperature_near_one_when_calibrated():
    logits, labels = make_data(scale=1.0)
    assert fit_temperature(logits, labels) == pytest.approx(1.0, abs=0.2)


def test_calibrate_improves_nll_and_ece_not_accuracy():
    logits, labels = make_data(scale=3.0)
    result = calibrate(logits, labels)
    assert result["temperature"] > 1.5
    assert result["nll_after"] < result["nll_before"]
    assert result["ece_after"] < result["ece_before"]
    assert result["accuracy"] == pytest.approx(
        np.mean(logits.argmax(axis=1) == labels))
    assert result["n_samples"] == 2000 and result["n_classes"] == 5


def test_ece_perfect_and_terrible():
    # Always confident and always right -> ECE 0.
    probs = np.array([[1.0, 0.0]] * 10)
    assert expected_calibration_error(probs, [0] * 10) == 0.0
    # Always confident and always wrong -> ECE 1.
    assert expected_calibration_error(probs, [1] * 10) == pytest.approx(1.0)
    # 50% confident, 50% right -> ECE ~0.
    probs = np.array([[0.5, 0.5]] * 100)
    labels = [0] * 50 + [1] * 50
    assert expected_calibration_error(probs, labels) == pytest.approx(0.0)


def test_ece_known_value():
    # 10 samples at confidence 0.9, 8 correct: |0.8 - 0.9| = 0.1.
    probs = np.array([[0.9, 0.1]] * 10)
    labels = [0] * 8 + [1] * 2
    assert expected_calibration_error(probs, labels) == pytest.approx(0.1)


def test_invalid_logits_rejected():
    for bad in ([1.0, 2.0], [[1.0]], [], [[np.nan, 1.0]],
                [[np.inf, 1.0]], "abc", None):
        with pytest.raises(ValueError):
            softmax(bad)
        with pytest.raises(ValueError):
            fit_temperature(bad, [0])


def test_invalid_labels_rejected():
    logits = [[1.0, 2.0], [3.0, 4.0]]
    for bad in ([0], [0, 2], [0, -1], [0, 0.5], [0, "x"], [[0, 1], [1, 0]],
                [True, False]):
        with pytest.raises(ValueError):
            nll(logits, bad)
    # Integral floats are fine.
    assert nll(logits, [0.0, 1.0]) > 0


def test_invalid_temperature_and_bounds_rejected():
    for bad in (0, -1, float("inf"), float("nan"), "2", True, None):
        with pytest.raises(ValueError):
            softmax([[1.0, 2.0]], bad)
    logits, labels = make_data(n=50)
    for bad_bounds in ((2.0, 1.0), (1.0, 1.0), (0, 5), (5,), "wide"):
        with pytest.raises(ValueError):
            fit_temperature(logits, labels, bounds=bad_bounds)
    with pytest.raises(ValueError):
        fit_temperature(logits, labels, tol=0)


def test_invalid_probs_and_bins_rejected():
    with pytest.raises(ValueError):
        expected_calibration_error([[0.5, 0.6]], [0])       # rows != 1
    with pytest.raises(ValueError):
        expected_calibration_error([[1.2, -0.2]], [0])      # out of range
    with pytest.raises(ValueError):
        expected_calibration_error([[0.5, 0.5]], [0], n_bins=0)
    with pytest.raises(ValueError):
        expected_calibration_error([[0.5, 0.5]], [0], n_bins=2.5)
    with pytest.raises(ValueError):
        expected_calibration_error([0.5, 0.5], [0])         # 1-D
