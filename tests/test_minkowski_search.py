import numpy as np
import pytest
from minkowski_search.minkowski_search import (
    MinkowskiSearch, minkowski_distance)


def make_blobs(seed=0, n=900):
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [3.5, 3.5], [0.0, 3.5]])
    y = rng.integers(0, 3, n)
    return centers[y] + rng.normal(0, 1.0, (n, 2)), y


def test_distance_known_values():
    a, b = np.array([0.0, 0.0]), np.array([3.0, 4.0])
    assert minkowski_distance(a, b, p=1) == pytest.approx(7.0)
    assert minkowski_distance(a, b, p=2) == pytest.approx(5.0)
    assert minkowski_distance(a, b, p=np.inf) == pytest.approx(4.0)
    assert minkowski_distance(a, a, p=2) == 0.0


def test_distance_symmetric_and_triangle_inequality():
    rng = np.random.default_rng(0)
    a, b, c = rng.normal(0, 1, (3, 4))
    for p in (1, 1.5, 2, 5, np.inf):
        assert minkowski_distance(a, b, p) == pytest.approx(
            minkowski_distance(b, a, p))
        assert minkowski_distance(a, c, p) <= (
            minkowski_distance(a, b, p) + minkowski_distance(b, c, p) + 1e-9)


def test_p_below_one_rejected():
    for p in (0.5, 0, -2, np.nan):
        with pytest.raises(ValueError, match="p must be"):
            MinkowskiSearch(p=p)
        with pytest.raises(ValueError, match="p must be"):
            minkowski_distance([0.0], [1.0], p=p)


def test_accuracy_for_each_p():
    X, y = make_blobs()
    for p in (1, 2, 3, np.inf):
        m = MinkowskiSearch(p=p, k=5).fit(X[:600], y[:600])
        assert m.score(X[600:], y[600:]) > 0.9


def test_kneighbors_sorted_and_shaped():
    X, y = make_blobs()
    m = MinkowskiSearch(p=2, k=5).fit(X, y)
    dists, idx = m.kneighbors(X[:10])
    assert dists.shape == idx.shape == (10, 5)
    assert np.all(np.diff(dists, axis=1) >= -1e-12)
    # Querying a training point finds itself first at distance 0.
    assert idx[0, 0] == 0 and dists[0, 0] == pytest.approx(0.0)


def test_kneighbors_matches_manual_distance():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [5.0, 5.0]])
    m = MinkowskiSearch(p=1, k=2).fit(X)
    dists, idx = m.kneighbors(np.array([[0.0, 0.0]]), k=3)
    assert idx[0].tolist() == [0, 1, 2]
    assert dists[0].tolist() == pytest.approx([0.0, 1.0, 2.0])


def test_radius_neighbors():
    X = np.array([[0.0, 0.0], [0.5, 0.0], [3.0, 0.0], [0.0, 0.9]])
    m = MinkowskiSearch(p=2, k=1).fit(X)
    (idx, dists), (empty_idx, _) = m.radius_neighbors(
        np.array([[0.0, 0.0], [10.0, 10.0]]), radius=1.0)
    assert idx.tolist() == [0, 1, 3]
    assert np.all(dists <= 1.0) and np.all(np.diff(dists) >= 0)
    assert len(empty_idx) == 0


def test_radius_zero_finds_exact_matches_only():
    X, y = make_blobs()
    m = MinkowskiSearch(p=2, k=1).fit(X, y)
    (idx, dists), = m.radius_neighbors(X[:1], radius=0.0)
    assert idx.tolist() == [0] and dists[0] == 0.0


def test_proba_rows_sum_to_one():
    X, y = make_blobs()
    for weights in ("uniform", "distance"):
        proba = MinkowskiSearch(p=2, k=7, weights=weights).fit(
            X, y).predict_proba(X[:20])
        assert proba.shape == (20, 3)
        assert np.allclose(proba.sum(axis=1), 1.0)


def test_distance_weights_exact_match_wins():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [5.0, 5.0]])
    y = np.array([1, 0, 0, 0])
    m = MinkowskiSearch(p=2, k=3, weights="distance").fit(X, y)
    assert m.predict(np.array([[0.0, 0.0]]))[0] == 1


def test_predict_matches_proba_argmax():
    X, y = make_blobs()
    m = MinkowskiSearch(p=1, k=5).fit(X, y)
    assert np.array_equal(
        m.predict(X[:50]),
        m.classes_[np.argmax(m.predict_proba(X[:50]), axis=1)])


def test_unlabelled_fit_search_only():
    X, _ = make_blobs()
    m = MinkowskiSearch(p=2, k=3).fit(X)
    dists, _ = m.kneighbors(X[:5])
    assert dists.shape == (5, 3)
    with pytest.raises(ValueError, match="no labels"):
        m.predict(X[:5])


def test_string_labels():
    X, y = make_blobs()
    labels = np.array(["a", "b", "c"])[y]
    m = MinkowskiSearch(p=2, k=5).fit(X, labels)
    assert set(m.predict(X[:10])) <= {"a", "b", "c"}
    assert m.score(X, labels) > 0.9


def test_invalid_params_and_k():
    with pytest.raises(ValueError, match="k must"):
        MinkowskiSearch(k=0)
    with pytest.raises(ValueError, match="weights"):
        MinkowskiSearch(weights="gaussian")
    X, y = make_blobs(n=30)
    with pytest.raises(ValueError, match="exceeds"):
        MinkowskiSearch(k=31).fit(X, y)
    m = MinkowskiSearch(k=5).fit(X, y)
    with pytest.raises(ValueError, match="k must"):
        m.kneighbors(X[:2], k=31)
    with pytest.raises(ValueError, match="radius"):
        m.radius_neighbors(X[:2], radius=-1)


def test_shape_validation():
    X, y = make_blobs()
    with pytest.raises(ValueError):
        MinkowskiSearch().fit(np.ones(4), np.array([0, 1, 0, 1]))
    with pytest.raises(ValueError):
        MinkowskiSearch().fit(X, y[:-1])
    with pytest.raises(ValueError, match="two classes"):
        MinkowskiSearch(k=2).fit(np.ones((10, 2)), np.zeros(10, int))
    with pytest.raises(ValueError, match="finite"):
        MinkowskiSearch().fit(np.full((10, 2), np.inf),
                              np.array([0, 1] * 5))
    with pytest.raises(ValueError):
        minkowski_distance([0.0, 1.0], [0.0], p=2)


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        MinkowskiSearch().predict(np.ones((2, 2)))
    X, y = make_blobs()
    m = MinkowskiSearch().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.kneighbors(np.ones((2, 5)))
