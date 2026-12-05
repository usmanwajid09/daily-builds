"""Tests for fuzzy_cmeans."""
import numpy as np
import pytest

from fuzzy_cmeans.model import FuzzyCMeans


def blobs(seed=42):
    rng = np.random.default_rng(seed)
    n = 40
    X = np.vstack([rng.normal(loc=c, scale=0.7, size=(n, 2))
                   for c in ([0.0, 0.0], [5.0, 0.0], [0.0, 5.0])])
    y = np.array([0] * n + [1] * n + [2] * n)
    return X, y


def test_membership_rows_sum_to_one():
    X, _ = blobs()
    m = FuzzyCMeans(n_clusters=3, random_state=0).fit(X)
    assert np.allclose(m.membership_.sum(axis=1), 1.0)
    assert np.all((m.membership_ >= 0) & (m.membership_ <= 1))


def test_centres_near_true_blobs():
    X, _ = blobs()
    m = FuzzyCMeans(n_clusters=3, random_state=0).fit(X)
    centres = sorted([tuple(np.round(c, 1)) for c in m.cluster_centers_])
    assert any(abs(c[0]) < 0.5 and abs(c[1]) < 0.5 for c in centres)
    assert any(abs(c[0] - 5) < 0.5 and abs(c[1]) < 0.5 for c in centres)


def test_labels_recover_blobs():
    X, y = blobs()
    m = FuzzyCMeans(n_clusters=3, random_state=0).fit(X)
    from itertools import permutations
    best = max(np.mean([p[l] for l in m.labels_] == y)
               for p in permutations(range(3)))
    assert best > 0.9


def test_partition_coefficient_range():
    X, _ = blobs()
    m = FuzzyCMeans(n_clusters=3, random_state=0).fit(X)
    pc = m.partition_coefficient()
    assert 1 / 3 <= pc <= 1.0
    assert pc > 0.8  # well-separated blobs should be crisp
    pe = m.partition_entropy()
    assert 0.0 <= pe <= np.log(3)


def test_larger_m_is_softer():
    X, _ = blobs()
    crisp = FuzzyCMeans(n_clusters=3, m=1.2, random_state=0).fit(X)
    soft = FuzzyCMeans(n_clusters=3, m=3.0, random_state=0).fit(X)
    assert (crisp.partition_coefficient()
            > soft.partition_coefficient())


def test_predict_matches_labels_and_membership():
    X, _ = blobs()
    m = FuzzyCMeans(n_clusters=3, random_state=0).fit(X)
    assert np.array_equal(m.predict(X), m.labels_)
    U = m.predict_membership(X[:5])
    assert U.shape == (5, 3)
    assert np.allclose(U.sum(axis=1), 1.0)


def test_invalid_n_clusters():
    with pytest.raises(ValueError):
        FuzzyCMeans(n_clusters=1)
    with pytest.raises(ValueError):
        FuzzyCMeans(n_clusters=0)


def test_invalid_fuzzifier():
    with pytest.raises(ValueError):
        FuzzyCMeans(m=1.0)
    with pytest.raises(ValueError):
        FuzzyCMeans(m=0.5)


def test_invalid_X():
    with pytest.raises(ValueError):
        FuzzyCMeans().fit(np.array([1.0, 2.0, 3.0]))  # 1-D
    X = np.array([[0.0, 0.0], [np.nan, 1.0]])
    with pytest.raises(ValueError):
        FuzzyCMeans().fit(X)
    with pytest.raises(ValueError):
        FuzzyCMeans(n_clusters=5).fit(np.zeros((3, 2)))


def test_predict_before_fit_raises():
    m = FuzzyCMeans()
    with pytest.raises(ValueError):
        m.predict(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        m.partition_coefficient()


def test_deterministic_with_seed():
    X, _ = blobs()
    a = FuzzyCMeans(n_clusters=3, random_state=7).fit(X)
    b = FuzzyCMeans(n_clusters=3, random_state=7).fit(X)
    assert np.allclose(a.cluster_centers_, b.cluster_centers_)
