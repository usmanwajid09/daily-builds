"""Tests for kmeans_pp_seeding.kmeans_pp.KMeansPP."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from kmeans_pp_seeding import KMeansPP, kmeans_plusplus_init


def _blobs(seed=0, n=100):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [8, 0], [0, 8]], dtype=float)
    X = np.vstack([rng.normal(c, 0.5, (n, 2)) for c in centers])
    return X, np.repeat(np.arange(3), n), centers


def _purity(labels, y, k=3):
    return sum(np.bincount(y[labels == c], minlength=k).max()
               for c in range(k) if np.any(labels == c)) / len(y)


def test_recovers_blobs():
    X, y, centers = _blobs()
    km = KMeansPP(n_clusters=3, random_state=0).fit(X)
    assert _purity(km.labels_, y) > 0.98
    for c in centers:
        assert np.min(np.linalg.norm(km.cluster_centers_ - c, axis=1)) < 0.3


def test_inertia_matches_definition():
    X, y, _ = _blobs()
    km = KMeansPP(n_clusters=3, random_state=1).fit(X)
    manual = np.sum((X - km.cluster_centers_[km.labels_]) ** 2)
    assert km.inertia_ == pytest.approx(manual)


def test_plusplus_beats_random_on_average():
    # One big blob + small ones: random seeds often miss a small blob.
    rng = np.random.default_rng(42)
    centers = np.array([[0, 0], [6, 0], [0, 6], [6, 6], [3, 10]], float)
    X = np.vstack([rng.normal(c, 0.8, (n, 2))
                   for c, n in zip(centers, [300, 60, 60, 60, 60])])
    pp = np.mean([KMeansPP(5, init="k-means++", random_state=s).fit(X).inertia_
                  for s in range(30)])
    rnd = np.mean([KMeansPP(5, init="random", random_state=s).fit(X).inertia_
                   for s in range(30)])
    assert pp < rnd


def test_seeding_returns_data_points_and_spreads():
    X, _, _ = _blobs()
    seeds = kmeans_plusplus_init(X, 3, np.random.default_rng(3))
    assert seeds.shape == (3, 2)
    for s in seeds:  # every seed is an actual data row
        assert np.min(np.linalg.norm(X - s, axis=1)) == pytest.approx(0.0)
    # Seeds land in different blobs (pairwise far apart).
    d = [np.linalg.norm(seeds[i] - seeds[j])
         for i in range(3) for j in range(i + 1, 3)]
    assert min(d) > 4.0


def test_deterministic_with_seed():
    X, _, _ = _blobs()
    a = KMeansPP(3, random_state=7).fit(X)
    b = KMeansPP(3, random_state=7).fit(X)
    assert np.array_equal(a.labels_, b.labels_)
    assert a.inertia_ == b.inertia_


def test_predict_and_fit_predict():
    X, y, _ = _blobs()
    km = KMeansPP(3, random_state=0)
    labels = km.fit_predict(X)
    assert np.array_equal(labels, km.labels_)
    assert np.array_equal(km.predict(X), km.labels_)


def test_n_init_keeps_best():
    X, _, _ = _blobs()
    one = KMeansPP(3, init="random", random_state=5).fit(X)
    many = KMeansPP(3, init="random", n_init=10, random_state=5).fit(X)
    assert many.inertia_ <= one.inertia_


def test_single_cluster():
    X, _, _ = _blobs()
    km = KMeansPP(1, random_state=0).fit(X)
    assert np.all(km.labels_ == 0)
    assert km.cluster_centers_[0] == pytest.approx(X.mean(axis=0))


def test_duplicate_points_do_not_crash():
    X = np.array([[0.0, 0.0]] * 10 + [[5.0, 5.0]] * 10)
    km = KMeansPP(3, random_state=0).fit(X)  # k > distinct points
    assert np.isfinite(km.inertia_)


def test_invalid_params_raise():
    with pytest.raises(ValueError, match="n_clusters"):
        KMeansPP(0)
    with pytest.raises(ValueError, match="init"):
        KMeansPP(3, init="kmeans++")
    with pytest.raises(ValueError, match="max_iter"):
        KMeansPP(3, max_iter=0)


def test_invalid_data_raises():
    X, _, _ = _blobs()
    with pytest.raises(ValueError, match="exceeds n_samples"):
        KMeansPP(10_000).fit(X)
    with pytest.raises(ValueError, match="2D"):
        KMeansPP(3).fit(X[:, 0])
    bad = X.copy(); bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        KMeansPP(3).fit(bad)
    with pytest.raises(ValueError, match="n_clusters"):
        kmeans_plusplus_init(X, 0, np.random.default_rng(0))


def test_predict_before_fit_and_shape_mismatch():
    with pytest.raises(RuntimeError, match="not fitted"):
        KMeansPP(3).predict(np.zeros((2, 2)))
    X, _, _ = _blobs()
    km = KMeansPP(3, random_state=0).fit(X)
    with pytest.raises(ValueError, match="features"):
        km.predict(np.zeros((2, 4)))
