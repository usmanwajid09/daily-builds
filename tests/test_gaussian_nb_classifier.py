"""Tests for gaussian_nb_classifier.gaussian_nb.GaussianNB."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from gaussian_nb_classifier import GaussianNB


def _blobs(seed=0, n=150):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 1.0, (n, 2)),
                   rng.normal([4, 4], 1.0, (n, 2)),
                   rng.normal([0, 5], 0.7, (n, 2))])
    y = np.repeat([0, 1, 2], n)
    return X, y


def test_accuracy_on_blobs():
    X, y = _blobs()
    clf = GaussianNB().fit(X, y)
    assert clf.score(X, y) > 0.95


def test_theta_and_priors_recovered():
    X, y = _blobs(n=2000)
    clf = GaussianNB().fit(X, y)
    assert clf.theta_[1] == pytest.approx([4, 4], abs=0.15)
    assert clf.class_prior_ == pytest.approx([1 / 3] * 3, abs=0.01)
    assert clf.var_[0] == pytest.approx([1, 1], abs=0.15)


def test_proba_rows_sum_to_one():
    X, y = _blobs()
    clf = GaussianNB().fit(X, y)
    p = clf.predict_proba(X[:20])
    assert p.shape == (20, 3)
    assert p.sum(axis=1) == pytest.approx(np.ones(20))
    assert np.all(p >= 0)


def test_log_proba_consistent_with_proba_and_predict():
    X, y = _blobs()
    clf = GaussianNB().fit(X, y)
    lp = clf.predict_log_proba(X[:30])
    assert np.exp(lp) == pytest.approx(clf.predict_proba(X[:30]))
    assert np.array_equal(clf.classes_[np.argmax(lp, axis=1)],
                          clf.predict(X[:30]))


def test_string_labels():
    X, y = _blobs()
    labels = np.array(["a", "b", "c"])[y]
    clf = GaussianNB().fit(X, labels)
    assert set(clf.predict(X[:5])) <= {"a", "b", "c"}
    assert clf.score(X, labels) > 0.95


def test_custom_priors_shift_predictions():
    # Identical class distributions: only the prior can decide.
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (200, 2))
    y = np.array([0] * 100 + [1] * 100)
    clf = GaussianNB(priors=[0.99, 0.01]).fit(X, y)
    assert np.all(clf.predict(X) == 0)
    clf2 = GaussianNB(priors=[0.01, 0.99]).fit(X, y)
    assert np.all(clf2.predict(X) == 1)


def test_constant_feature_does_not_crash():
    X, y = _blobs()
    X = np.column_stack([X, np.full(len(y), 7.0)])
    clf = GaussianNB().fit(X, y)
    assert np.all(np.isfinite(clf.predict_proba(X[:10])))
    assert clf.score(X, y) > 0.95


def test_single_sample_per_class():
    X = np.array([[0.0], [10.0]])
    clf = GaussianNB().fit(X, np.array([0, 1]))
    assert list(clf.predict(np.array([[1.0], [9.0]]))) == [0, 1]


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        GaussianNB().predict(np.zeros((2, 2)))


def test_invalid_priors_raise():
    X, y = _blobs()
    with pytest.raises(ValueError, match="priors"):
        GaussianNB(priors=[0.5, 0.5]).fit(X, y)          # wrong length
    with pytest.raises(ValueError, match="sum to 1"):
        GaussianNB(priors=[0.5, 0.5, 0.5]).fit(X, y)     # bad sum
    with pytest.raises(ValueError, match="non-negative"):
        GaussianNB(priors=[1.2, -0.2, 0.0]).fit(X, y)


def test_invalid_inputs_raise():
    X, y = _blobs()
    with pytest.raises(ValueError, match="2D"):
        GaussianNB().fit(X[:, 0], y)
    with pytest.raises(ValueError, match="y must"):
        GaussianNB().fit(X, y[:-1])
    bad = X.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        GaussianNB().fit(bad, y)
    with pytest.raises(ValueError, match="var_smoothing"):
        GaussianNB(var_smoothing=-1)


def test_feature_count_mismatch_raises():
    X, y = _blobs()
    clf = GaussianNB().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        clf.predict(np.zeros((3, 5)))
