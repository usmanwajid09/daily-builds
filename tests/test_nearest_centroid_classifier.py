import numpy as np
import pytest
from nearest_centroid_classifier.nearest_centroid_classifier import (
    NearestCentroidClassifier)


def make_blobs(seed=0, n=900):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [4.0, 4.0], [0.0, 4.0]])
    y = rng.integers(0, 3, n)
    return centers[y] + rng.normal(0, 1.0, (n, 2)), y


def test_accuracy_euclidean():
    X, y = make_blobs()
    m = NearestCentroidClassifier().fit(X[:600], y[:600])
    assert m.score(X[600:], y[600:]) > 0.9


def test_accuracy_manhattan():
    X, y = make_blobs()
    m = NearestCentroidClassifier(metric="manhattan").fit(X[:600], y[:600])
    assert m.score(X[600:], y[600:]) > 0.9


def test_centroids_are_class_means():
    X = np.array([[0.0, 0.0], [2.0, 2.0], [10.0, 10.0], [12.0, 8.0]])
    y = np.array([0, 0, 1, 1])
    m = NearestCentroidClassifier().fit(X, y)
    assert np.allclose(m.centroids_, [[1, 1], [11, 9]])
    assert np.allclose(m.overall_mean_, [6, 5])


def test_shrinkage_moves_toward_overall_mean():
    X, y = make_blobs()
    plain = NearestCentroidClassifier().fit(X, y)
    shrunk = NearestCentroidClassifier(shrink_threshold=0.5).fit(X, y)
    d_plain = np.abs(plain.centroids_ - plain.overall_mean_)
    d_shrunk = np.abs(shrunk.centroids_ - shrunk.overall_mean_)
    assert np.all(d_shrunk <= d_plain + 1e-12)
    assert np.allclose(shrunk.raw_centroids_, plain.centroids_)


def test_large_shrinkage_collapses_to_overall_mean():
    X, y = make_blobs()
    m = NearestCentroidClassifier(shrink_threshold=100.0).fit(X, y)
    assert np.allclose(m.centroids_,
                       np.tile(m.overall_mean_, (3, 1)))


def test_shrinkage_keeps_accuracy():
    X, y = make_blobs()
    m = NearestCentroidClassifier(shrink_threshold=0.3).fit(X[:600], y[:600])
    assert m.score(X[600:], y[600:]) > 0.9


def test_proba_rows_sum_to_one():
    X, y = make_blobs()
    proba = NearestCentroidClassifier().fit(X, y).predict_proba(X[:25])
    assert proba.shape == (25, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all((proba >= 0) & (proba <= 1))


def test_predict_matches_proba_argmax():
    X, y = make_blobs()
    m = NearestCentroidClassifier().fit(X, y)
    assert np.array_equal(
        m.predict(X), m.classes_[np.argmax(m.predict_proba(X), axis=1)])


def test_point_at_centroid_gets_highest_proba():
    X, y = make_blobs()
    m = NearestCentroidClassifier().fit(X, y)
    proba = m.predict_proba(m.centroids_)
    assert np.array_equal(np.argmax(proba, axis=1), [0, 1, 2])


def test_lower_temperature_sharpens_proba():
    X, y = make_blobs()
    sharp = NearestCentroidClassifier(temperature=0.1).fit(X, y)
    soft = NearestCentroidClassifier(temperature=10.0).fit(X, y)
    assert (sharp.predict_proba(X[:50]).max(axis=1).mean()
            > soft.predict_proba(X[:50]).max(axis=1).mean())


def test_string_labels():
    X, y = make_blobs()
    labels = np.array(["a", "b", "c"])[y]
    m = NearestCentroidClassifier().fit(X, labels)
    assert set(m.predict(X[:10])) <= {"a", "b", "c"}
    assert m.score(X, labels) > 0.9


def test_distances_shape_and_nonnegative():
    X, y = make_blobs()
    m = NearestCentroidClassifier(metric="manhattan").fit(X, y)
    d = m.distances(X[:7])
    assert d.shape == (7, 3) and np.all(d >= 0)


def test_invalid_params():
    with pytest.raises(ValueError, match="metric"):
        NearestCentroidClassifier(metric="cosine")
    with pytest.raises(ValueError, match="shrink_threshold"):
        NearestCentroidClassifier(shrink_threshold=-1)
    with pytest.raises(ValueError, match="temperature"):
        NearestCentroidClassifier(temperature=0)


def test_single_class_and_shape_validation():
    with pytest.raises(ValueError, match="two classes"):
        NearestCentroidClassifier().fit(np.ones((4, 2)), np.zeros(4, int))
    with pytest.raises(ValueError):
        NearestCentroidClassifier().fit(np.ones(4), np.array([0, 1, 0, 1]))
    with pytest.raises(ValueError):
        NearestCentroidClassifier().fit(np.ones((4, 2)), np.array([0, 1]))
    with pytest.raises(ValueError, match="finite"):
        NearestCentroidClassifier().fit(
            np.array([[np.nan, 1.0], [0.0, 1.0]]), np.array([0, 1]))


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        NearestCentroidClassifier().predict(np.ones((2, 2)))
    X, y = make_blobs()
    m = NearestCentroidClassifier().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 5)))
