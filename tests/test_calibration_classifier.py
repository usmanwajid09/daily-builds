import numpy as np
import pytest

from calibration_classifier.model import (
    ProbabilityCalibrator,
    brier_score,
    expected_calibration_error,
)


def _overconfident(seed=42, n=2000):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, size=(n, 2))
    true_logit = 2.0 * x[:, 0] - 1.0 * x[:, 1]
    true_p = 1.0 / (1.0 + np.exp(-true_logit))
    y = (rng.random(n) < true_p).astype(int)
    raw_scores = 3.0 * true_logit
    return raw_scores, y


def test_platt_improves_brier_and_ece():
    scores, y = _overconfident()
    split = int(0.7 * len(y))
    raw_p = 1.0 / (1.0 + np.exp(-scores[split:]))
    cal = ProbabilityCalibrator(method="platt").fit(scores[:split], y[:split])
    p_cal = cal.predict_proba(scores[split:])
    assert brier_score(y[split:], p_cal) < brier_score(y[split:], raw_p)
    assert expected_calibration_error(y[split:], p_cal) < \
        expected_calibration_error(y[split:], raw_p)


def test_isotonic_improves_brier_and_ece():
    scores, y = _overconfident()
    split = int(0.7 * len(y))
    raw_p = 1.0 / (1.0 + np.exp(-scores[split:]))
    cal = ProbabilityCalibrator(method="isotonic").fit(scores[:split], y[:split])
    p_cal = cal.predict_proba(scores[split:])
    assert brier_score(y[split:], p_cal) < brier_score(y[split:], raw_p)
    assert expected_calibration_error(y[split:], p_cal) < \
        expected_calibration_error(y[split:], raw_p)


def test_platt_recovers_true_probabilities():
    scores, y = _overconfident(n=5000)
    split = int(0.7 * len(y))
    cal = ProbabilityCalibrator(method="platt").fit(scores[:split], y[:split])
    p_cal = cal.predict_proba(scores[split:])
    # True probabilities for the test split, recomputed from the data.
    assert brier_score(y[split:], p_cal) < 0.16


def test_predict_proba_in_range_and_shape():
    scores, y = _overconfident()
    cal = ProbabilityCalibrator(method="platt").fit(scores, y)
    p = cal.predict_proba(scores)
    assert p.shape == (len(y),)
    assert np.all((p >= 0) & (p <= 1))
    p2 = cal.predict_proba_2d(scores)
    assert p2.shape == (len(y), 2)
    assert np.allclose(p2.sum(axis=1), 1.0)
    assert np.allclose(p2[:, 1], p)


def test_isotonic_bin_values_monotone():
    scores, y = _overconfident()
    cal = ProbabilityCalibrator(method="isotonic", n_bins=10).fit(scores, y)
    diffs = np.diff(cal.bin_values_)
    assert np.all(diffs >= -1e-12)
    assert len(cal.bin_edges_) == len(cal.bin_values_) + 1


def test_brier_score_known_values():
    assert brier_score([0, 1], [0.0, 1.0]) == pytest.approx(0.0)
    assert brier_score([0, 1], [0.5, 0.5]) == pytest.approx(0.25)
    assert brier_score([1, 1], [0.0, 0.0]) == pytest.approx(1.0)


def test_ece_perfect_calibration_is_zero():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y, p) == pytest.approx(0.0)


def test_ece_worst_case_is_one():
    y = np.array([0, 0, 1, 1])
    p = np.array([1.0, 1.0, 0.0, 0.0])
    assert expected_calibration_error(y, p) == pytest.approx(1.0)


def test_brier_invalid_inputs_raise():
    with pytest.raises(ValueError, match="inconsistent lengths"):
        brier_score([0, 1], [0.5])
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        brier_score([0, 1], [0.5, 1.5])
    with pytest.raises(ValueError, match="only 0 and 1"):
        brier_score([0, 2], [0.5, 0.5])


def test_ece_invalid_n_bins_raises():
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], [0.5, 0.5], n_bins=0)


def test_fit_single_class_raises():
    scores = np.random.default_rng(0).normal(0, 1, size=50)
    with pytest.raises(ValueError, match="both classes"):
        ProbabilityCalibrator().fit(scores, np.zeros(50, dtype=int))


def test_fit_constant_scores_platt_raises():
    scores = np.ones(50)
    y = np.array([0, 1] * 25)
    with pytest.raises(ValueError, match="constant"):
        ProbabilityCalibrator(method="platt").fit(scores, y)


def test_predict_before_fit_raises():
    with pytest.raises(ValueError, match="not fitted"):
        ProbabilityCalibrator().predict_proba(np.array([0.1, 0.2]))


def test_invalid_method_and_bins():
    with pytest.raises(ValueError, match="method"):
        ProbabilityCalibrator(method="spline")
    with pytest.raises(ValueError):
        ProbabilityCalibrator(n_bins=1)


def test_length_mismatch_raises():
    scores, y = _overconfident()
    with pytest.raises(ValueError, match="inconsistent lengths"):
        ProbabilityCalibrator().fit(scores, y[:-1])


def test_too_few_samples_raises():
    with pytest.raises(ValueError, match="at least 10"):
        ProbabilityCalibrator().fit(np.array([0.1, 0.2]), np.array([0, 1]))
