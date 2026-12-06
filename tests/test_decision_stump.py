"""Tests for decision_stump.stump.DecisionStump."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from decision_stump import DecisionStump


def _threshold_data(seed=0, n=200, noise=0.0):
    """Clean 1D-threshold problem: y = 1 iff x0 > 0.5, x1 pure noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, size=(n, 2))
    y = (x[:, 0] > 0.5).astype(int)
    if noise:
        flip = rng.random(n) < noise
        y[flip] = 1 - y[flip]
    return x, y


def test_picks_correct_feature_and_threshold():
    x, y = _threshold_data()
    stump = DecisionStump().fit(x, y)
    assert stump.feature_index_ == 0
    assert stump.threshold_ == pytest.approx(0.5, abs=0.05)


def test_accuracy_on_threshold_problem():
    x, y = _threshold_data()
    stump = DecisionStump().fit(x, y)
    assert stump.score(x, y) >= 0.9
    assert np.mean(stump.predict(x) == y) >= 0.9


def test_entropy_criterion_picks_same_feature():
    x, y = _threshold_data()
    stump = DecisionStump(criterion="entropy").fit(x, y)
    assert stump.feature_index_ == 0
    assert stump.threshold_ == pytest.approx(0.5, abs=0.05)
    assert stump.score(x, y) >= 0.9


def test_predict_before_fit_raises():
    stump = DecisionStump()
    with pytest.raises((RuntimeError, AttributeError)):
        stump.predict(np.array([[0.2, 0.3]]))


def test_predict_proba_before_fit_raises():
    stump = DecisionStump()
    with pytest.raises((RuntimeError, AttributeError)):
        stump.predict_proba(np.array([[0.2, 0.3]]))


def test_invalid_criterion_raises():
    with pytest.raises(ValueError, match="criterion"):
        DecisionStump(criterion="variance")


def test_single_class_y_raises():
    x = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    with pytest.raises(ValueError, match="at least 2 classes"):
        DecisionStump().fit(x, np.array([1, 1, 1]))


def test_length_mismatch_raises():
    x = np.array([[0.1, 0.2], [0.3, 0.4]])
    with pytest.raises(ValueError, match="match"):
        DecisionStump().fit(x, np.array([0, 1, 0]))


def test_1d_x_raises():
    with pytest.raises(ValueError, match="2D"):
        DecisionStump().fit(np.array([0.1, 0.2, 0.3]),
                            np.array([0, 1, 0]))


def test_too_few_samples_raises():
    with pytest.raises(ValueError, match="at least 2 samples"):
        DecisionStump().fit(np.array([[0.1, 0.2]]), np.array([0]))


def test_constant_feature_not_chosen():
    rng = np.random.default_rng(1)
    x0 = rng.uniform(0, 1, size=100)
    x = np.column_stack([np.full(100, 7.0), x0])  # feature 0 constant
    y = (x0 > 0.5).astype(int)
    stump = DecisionStump().fit(x, y)
    assert stump.feature_index_ == 1
    assert stump.score(x, y) >= 0.9


def test_predict_proba_rows_sum_to_one():
    x, y = _threshold_data(noise=0.05)
    stump = DecisionStump().fit(x, y)
    proba = stump.predict_proba(x)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all((proba >= 0) & (proba <= 1))


def test_score_returns_float_in_range():
    x, y = _threshold_data(noise=0.05)
    stump = DecisionStump().fit(x, y)
    s = stump.score(x, y)
    assert isinstance(s, float)
    assert 0.0 <= s <= 1.0


def test_multiclass_works():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, size=(150, 1))
    y = np.digitize(x[:, 0], [1 / 3, 2 / 3])  # classes 0, 1, 2
    stump = DecisionStump().fit(x, y)
    assert stump.feature_index_ == 0
    assert set(stump.classes_.tolist()) == {0, 1, 2}
    pred = stump.predict(x)
    assert set(np.unique(pred).tolist()) <= {0, 1, 2}
    proba = stump.predict_proba(x)
    assert proba.shape == (150, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_no_split_fallback_predicts_majority():
    x = np.full((6, 2), 3.0)  # every feature constant: no valid split
    y = np.array([0, 0, 0, 0, 1, 1])
    stump = DecisionStump().fit(x, y)
    assert stump.feature_index_ is None
    assert stump.threshold_ is None
    assert stump.left_class_ == 0
    assert stump.right_class_ == 0
    assert np.all(stump.predict(x) == 0)
    proba = stump.predict_proba(x)
    assert np.allclose(proba.sum(axis=1), 1.0)
    # Global class proportions: 4/6 class 0, 2/6 class 1.
    assert np.allclose(proba[0], [2 / 3, 1 / 3])
