"""Tests for averaged_perceptron.averaged_perceptron.AveragedPerceptron."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from averaged_perceptron import AveragedPerceptron


def _blobs(seed=0, n=150, centers=((0, 0), (5, 0), (0, 5)), scale=0.6):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, scale, (n, 2)) for c in centers])
    y = np.repeat(np.arange(len(centers)), n)
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def test_multiclass_accuracy():
    X, y = _blobs()
    clf = AveragedPerceptron(max_iter=30, random_state=0).fit(X, y)
    assert clf.score(X, y) > 0.98
    assert clf.coef_.shape == (3, 2)


def test_binary_accuracy():
    X, y = _blobs(centers=((0, 0), (4, 4)))
    clf = AveragedPerceptron(max_iter=30, random_state=0).fit(X, y)
    assert clf.score(X, y) > 0.98
    assert clf.decision_function(X[:5]).shape == (5, 2)


def test_held_out_generalisation():
    X, y = _blobs(n=300)
    clf = AveragedPerceptron(max_iter=20, random_state=1).fit(X[:600], y[:600])
    assert clf.score(X[600:], y[600:]) > 0.95


def test_margin_positive_when_separable():
    X, y = _blobs()
    clf = AveragedPerceptron(max_iter=50, random_state=0).fit(X, y)
    m = clf.margins(X, y)
    assert clf.margin_ == pytest.approx(m.min())
    assert clf.margin_ > 0
    # Margin sign agrees with correctness.
    assert np.all((m > 0) == (clf.predict(X) == y))


def test_averaging_helps_on_noisy_data():
    # Overlapping classes: final-weights perceptron thrashes; the
    # averaged model should still learn something sensible.
    rng = np.random.default_rng(2)
    X = np.vstack([rng.normal([0, 0], 1.5, (300, 2)),
                   rng.normal([2, 2], 1.5, (300, 2))])
    y = np.array([0] * 300 + [1] * 300)
    clf = AveragedPerceptron(max_iter=30, random_state=0).fit(X, y)
    assert clf.score(X, y) > 0.80
    assert clf.n_updates_ > 0


def test_deterministic_with_seed():
    X, y = _blobs()
    a = AveragedPerceptron(random_state=3).fit(X, y)
    b = AveragedPerceptron(random_state=3).fit(X, y)
    assert np.array_equal(a.coef_, b.coef_)


def test_no_shuffle_and_no_intercept():
    # Symmetric binary problem: separable through the origin, so no
    # intercept is needed.
    X, y = _blobs(centers=((-3, 0), (3, 0)))
    clf = AveragedPerceptron(max_iter=30, shuffle=False,
                             fit_intercept=False).fit(X, y)
    assert clf.score(X, y) > 0.95
    assert np.all(clf.intercept_ == 0)


def test_string_labels():
    X, y = _blobs()
    labels = np.array(["x", "y", "z"])[y]
    clf = AveragedPerceptron(max_iter=30, random_state=0).fit(X, labels)
    assert clf.score(X, labels) > 0.98


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError, match="not fitted"):
        AveragedPerceptron().predict(np.zeros((2, 2)))


def test_invalid_params_raise():
    with pytest.raises(ValueError, match="eta0"):
        AveragedPerceptron(eta0=0)
    with pytest.raises(ValueError, match="max_iter"):
        AveragedPerceptron(max_iter=0)


def test_invalid_data_raises():
    X, y = _blobs()
    with pytest.raises(ValueError, match="2D"):
        AveragedPerceptron().fit(X[:, 0], y)
    with pytest.raises(ValueError, match="y must"):
        AveragedPerceptron().fit(X, y[:-2])
    with pytest.raises(ValueError, match="at least 2 classes"):
        AveragedPerceptron().fit(X, np.zeros(len(y), dtype=int))
    bad = X.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        AveragedPerceptron().fit(bad, y)


def test_shape_and_label_mismatch_raise():
    X, y = _blobs()
    clf = AveragedPerceptron(random_state=0).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        clf.predict(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="unknown label"):
        clf.margins(X[:4], np.array([0, 1, 2, 99]))
