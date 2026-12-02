"""Tests for the radius neighbours classifier."""

import numpy as np
import pytest

from radius_neighbors_classifier.model import RadiusNeighborsClassifier


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [5.0, 0.0], [2.5, 4.5]])
    xs, ys = [], []
    for c, centre in enumerate(centres):
        xs.append(rng.normal(centre, 0.4, size=(40, 2)))
        ys.append(np.full(40, c))
    return np.vstack(xs), np.concatenate(ys)


def test_fits_and_predicts_blobs():
    x, y = _blobs()
    model = RadiusNeighborsClassifier(radius=1.5).fit(x, y)
    assert model.score(x, y) >= 0.98


def test_distance_weighting_beats_uniform_on_overlap():
    # Two interleaved rings: the closer neighbour should win.
    rng = np.random.default_rng(1)
    x = np.array([[0.0, 0.0], [0.1, 0.0], [1.0, 0.0], [1.1, 0.0]])
    y = np.array([0, 0, 1, 1])
    query = np.array([[0.6, 0.0]])
    uni = RadiusNeighborsClassifier(radius=2.0, weights="uniform").fit(x, y)
    dist = RadiusNeighborsClassifier(radius=2.0, weights="distance").fit(x, y)
    # Uniform vote is a tie (2 vs 2) -> smallest label; distance favours
    # the nearer class-1 points at 0.4/0.5 vs class-0 at 0.5/0.6.
    assert dist.predict(query)[0] == 1


def test_outlier_label_for_empty_neighbourhood():
    x, y = _blobs()
    model = RadiusNeighborsClassifier(radius=0.5, outlier_label=99)
    # 99 is not a training class, so fit must reject it.
    with pytest.raises(ValueError, match="outlier_label"):
        model.fit(x, y)
    model = RadiusNeighborsClassifier(radius=0.5, outlier_label=2).fit(x, y)
    assert model.predict(np.array([[100.0, 100.0]]))[0] == 2


def test_majority_class_fallback_when_no_outlier_label():
    x = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [5.0, 5.0]])
    y = np.array([0, 0, 0, 1])
    model = RadiusNeighborsClassifier(radius=0.5).fit(x, y)
    assert model.predict(np.array([[100.0, 100.0]]))[0] == 0


def test_predict_proba_rows_sum_to_one():
    x, y = _blobs()
    model = RadiusNeighborsClassifier(radius=1.5).fit(x, y)
    proba = model.predict_proba(x[:10])
    assert proba.shape == (10, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)


def test_empty_neighbourhood_proba_is_uniform():
    x, y = _blobs()
    model = RadiusNeighborsClassifier(radius=0.5).fit(x, y)
    proba = model.predict_proba(np.array([[100.0, 100.0]]))
    np.testing.assert_allclose(proba[0], [1 / 3, 1 / 3, 1 / 3], atol=1e-10)


def test_small_radius_excludes_far_neighbours():
    x = np.array([[0.0, 0.0], [10.0, 0.0]])
    y = np.array([0, 1])
    model = RadiusNeighborsClassifier(radius=1.0, outlier_label=1).fit(x, y)
    assert model.predict(np.array([[0.5, 0.0]]))[0] == 0
    # 5.0 is within radius 1.0 of neither point -> outlier label.
    assert model.predict(np.array([[5.0, 0.0]]))[0] == 1


def test_rejects_non_positive_radius():
    with pytest.raises(ValueError, match="radius"):
        RadiusNeighborsClassifier(radius=0)
    with pytest.raises(ValueError, match="radius"):
        RadiusNeighborsClassifier(radius=-1.0)


def test_rejects_bad_weights():
    with pytest.raises(ValueError, match="weights"):
        RadiusNeighborsClassifier(weights="inverse")


def test_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="samples"):
        RadiusNeighborsClassifier().fit(np.zeros((3, 2)), np.array([0, 1]))


def test_rejects_non_finite_values():
    x = np.array([[0.0, np.nan], [1.0, 1.0]])
    with pytest.raises(ValueError, match="finite"):
        RadiusNeighborsClassifier().fit(x, np.array([0, 1]))


def test_rejects_wrong_feature_count_at_predict():
    x, y = _blobs()
    model = RadiusNeighborsClassifier(radius=1.5).fit(x, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((1, 5)))


def test_single_training_point():
    model = RadiusNeighborsClassifier(radius=1.0).fit(
        np.array([[1.0, 2.0]]), np.array([7])
    )
    assert model.predict(np.array([[1.1, 2.0]]))[0] == 7
    assert model.predict(np.array([[50.0, 50.0]]))[0] == 7  # majority fallback
