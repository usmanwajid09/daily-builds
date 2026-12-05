"""Tests for affinity_propagation."""
import numpy as np
import pytest

from affinity_propagation.model import AffinityPropagation


def blobs(seed=42):
    rng = np.random.default_rng(seed)
    n = 40
    X = np.vstack([rng.normal(loc=c, scale=0.6, size=(n, 2))
                   for c in ([0.0, 0.0], [5.0, 0.0], [0.0, 5.0])])
    y = np.array([0] * n + [1] * n + [2] * n)
    return X, y


def test_discovers_three_clusters():
    X, _ = blobs()
    m = AffinityPropagation(random_state=0).fit(X)
    assert len(m.cluster_centers_indices_) == 3


def test_labels_recover_blobs():
    X, y = blobs()
    m = AffinityPropagation(random_state=0).fit(X)
    from itertools import permutations
    best = max(np.mean([p[l] for l in m.labels_] == y)
               for p in permutations(range(3)))
    assert best > 0.9


def test_labels_are_0_to_k_minus_1():
    X, _ = blobs()
    m = AffinityPropagation(random_state=0).fit(X)
    k = len(m.cluster_centers_indices_)
    assert set(m.labels_.tolist()) == set(range(k))
    assert len(m.labels_) == len(X)


def test_cluster_sizes_balanced():
    X, _ = blobs()
    m = AffinityPropagation(random_state=0).fit(X)
    sizes = np.bincount(m.labels_)
    assert all(30 <= s <= 50 for s in sizes)


def test_higher_preference_more_clusters():
    X, _ = blobs()
    few = AffinityPropagation(random_state=0).fit(X)  # median preference
    many = AffinityPropagation(preference=-1.0, random_state=0).fit(X)
    assert len(many.cluster_centers_indices_) > len(few.cluster_centers_indices_)


def test_deterministic_with_seed():
    X, _ = blobs()
    a = AffinityPropagation(random_state=3).fit(X)
    b = AffinityPropagation(random_state=3).fit(X)
    assert np.array_equal(a.labels_, b.labels_)
    assert np.array_equal(a.cluster_centers_indices_,
                          b.cluster_centers_indices_)


def test_invalid_damping():
    with pytest.raises(ValueError):
        AffinityPropagation(damping=0.4)
    with pytest.raises(ValueError):
        AffinityPropagation(damping=1.0)


def test_invalid_X():
    with pytest.raises(ValueError):
        AffinityPropagation().fit(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        AffinityPropagation().fit(np.array([[0.0, np.inf], [1.0, 1.0]]))
    with pytest.raises(ValueError):
        AffinityPropagation().fit(np.zeros((1, 2)))


def test_predict_raises_not_implemented():
    X, _ = blobs()
    m = AffinityPropagation(random_state=0).fit(X)
    with pytest.raises(NotImplementedError):
        m.predict(X[:2])
    fresh = AffinityPropagation()
    with pytest.raises(ValueError):
        fresh.predict(X[:2])


def test_single_cluster_data():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 0.5, size=(30, 2))
    # Median preference splits one Gaussian blob into several exemplars;
    # a very low preference collapses it to a single cluster.
    m = AffinityPropagation(preference=-10.0, random_state=0).fit(X)
    assert len(m.cluster_centers_indices_) == 1
    assert set(m.labels_.tolist()) == {0}
