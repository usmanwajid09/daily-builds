"""Tests for permutation_importance."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from permutation_importance import (
    PermutationImportanceResult,
    permutation_importance,
    rank_features,
)


class ThresholdStub:
    """Stub classifier: label is 1 when feature 0 is positive."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return (np.asarray(X)[:, 0] > 0).astype(int)


class LinearStub:
    """Stub regressor: prediction is just feature 0."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X)[:, 0].astype(float)


def _classification_data(n=300, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, 4))
    y = (X[:, 0] + 0.3 * rng.normal(0, 1, size=n) > 0).astype(int)
    return X, y


def _regression_data(n=300, seed=7):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, size=(n, 4))
    y = X[:, 0] + 0.2 * rng.normal(0, 1, size=n)
    return X, y


def test_informative_feature_ranks_first():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=5, random_state=0
    )
    assert rank_features(result)[0] == 0
    assert result.importances_mean[0] > 0.2


def test_noise_features_near_zero_importance():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=5, random_state=0
    )
    # The stub only reads feature 0, so shuffling noise changes nothing.
    assert np.allclose(result.importances_mean[1:], 0.0, atol=1e-12)


def test_importances_shape():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=7, random_state=1
    )
    assert result.importances.shape == (4, 7)
    assert result.importances_mean.shape == (4,)
    assert result.importances_std.shape == (4,)


def test_std_non_negative():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=5, random_state=2
    )
    assert np.all(result.importances_std >= 0)


def test_baseline_score_is_float():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=3, random_state=0
    )
    assert isinstance(result.baseline_score, float)
    assert 0.0 <= result.baseline_score <= 1.0


def test_result_is_dataclass():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=3, random_state=0
    )
    assert isinstance(result, PermutationImportanceResult)


def test_model_without_predict_raises():
    X, y = _classification_data()

    class NoPredict:
        pass

    with pytest.raises(ValueError, match="predict"):
        permutation_importance(NoPredict(), X, y)


def test_xy_length_mismatch_raises():
    X, y = _classification_data()
    with pytest.raises(ValueError, match="must match"):
        permutation_importance(ThresholdStub(), X, y[:-5])


def test_x_not_2d_raises():
    X, y = _classification_data()
    with pytest.raises(ValueError, match="2D"):
        permutation_importance(ThresholdStub(), X[:, 0], y)


def test_n_repeats_zero_raises():
    X, y = _classification_data()
    with pytest.raises(ValueError, match="n_repeats"):
        permutation_importance(ThresholdStub(), X, y, n_repeats=0)


def test_unknown_scoring_raises():
    X, y = _classification_data()
    with pytest.raises(ValueError, match="unknown scoring"):
        permutation_importance(ThresholdStub(), X, y, scoring="f1")


def test_custom_callable_scoring():
    X, y = _classification_data()
    calls = []

    def my_score(model, X_, y_):
        calls.append(1)
        return float(np.mean(model.predict(X_) == y_))

    result = permutation_importance(
        ThresholdStub(), X, y, scoring=my_score, n_repeats=3, random_state=0
    )
    assert calls, "custom scorer was never called"
    assert result.importances_mean[0] > 0.2
    assert np.allclose(result.importances_mean[1:], 0.0, atol=1e-12)


def test_reproducibility_same_seed():
    X, y = _classification_data()
    r1 = permutation_importance(
        ThresholdStub(), X, y, n_repeats=5, random_state=42
    )
    r2 = permutation_importance(
        ThresholdStub(), X, y, n_repeats=5, random_state=42
    )
    assert np.array_equal(r1.importances, r2.importances)
    r3 = permutation_importance(
        ThresholdStub(), X, y, n_repeats=5, random_state=43
    )
    assert not np.array_equal(r1.importances, r3.importances)


def test_feature_names_stored():
    X, y = _classification_data()
    names = ["a", "b", "c", "d"]
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=3, random_state=0,
        feature_names=names,
    )
    assert result.feature_names == names


def test_feature_names_default_none():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=3, random_state=0
    )
    assert result.feature_names is None


def test_rank_features_descending_order():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, n_repeats=5, random_state=0
    )
    ranked = rank_features(result)
    assert ranked == [0, 1, 2, 3]
    means = result.importances_mean[ranked]
    assert np.all(np.diff(means) <= 0)


def test_explicit_accuracy_scoring():
    X, y = _classification_data()
    result = permutation_importance(
        ThresholdStub(), X, y, scoring="accuracy", n_repeats=3, random_state=0
    )
    assert result.importances_mean[0] > 0.2


def test_regression_defaults_to_r2():
    X, y = _regression_data()
    result = permutation_importance(
        LinearStub(), X, y, n_repeats=5, random_state=0
    )
    assert result.baseline_score > 0.9
    assert rank_features(result)[0] == 0
    assert result.importances_mean[0] > 0.5


def test_neg_mse_scoring():
    X, y = _regression_data()
    result = permutation_importance(
        LinearStub(), X, y, scoring="neg_mean_squared_error",
        n_repeats=3, random_state=0,
    )
    assert result.baseline_score < 0  # negative MSE
    assert rank_features(result)[0] == 0
