"""Tests for label_spreading.label_spreading.LabelSpreading."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from label_spreading import LabelSpreading


def _blobs(seed=0, n=100, n_labelled=6):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 0.6, (n, 2)),
                   rng.normal([5, 5], 0.6, (n, 2))])
    y_true = np.array([0] * n + [1] * n)
    y = np.full(2 * n, -1)
    idx = rng.choice(2 * n, size=n_labelled, replace=False)
    y[idx] = y_true[idx]
    # Guarantee both classes are labelled.
    y[0], y[-1] = 0, 1
    return X, y, y_true


def test_recovers_blobs_from_few_labels():
    X, y, y_true = _blobs()
    pred = LabelSpreading(alpha=0.8, kernel="rbf", gamma=2.0).fit_predict(X, y)
    assert np.mean(pred[y == -1] == y_true[y == -1]) > 0.97


def test_knn_kernel_recovers_blobs():
    X, y, y_true = _blobs()
    pred = LabelSpreading(alpha=0.8, kernel="knn",
                          n_neighbors=7).fit_predict(X, y)
    assert np.mean(pred[y == -1] == y_true[y == -1]) > 0.97


def test_label_distributions_are_probabilities():
    X, y, _ = _blobs()
    model = LabelSpreading(alpha=0.8, gamma=2.0).fit(X, y)
    d = model.label_distributions_
    assert d.shape == (len(y), 2)
    assert d.sum(axis=1) == pytest.approx(np.ones(len(y)))
    assert np.all(d >= 0)
    assert np.array_equal(model.classes_[np.argmax(d, axis=1)],
                          model.transduction_)


def test_soft_clamping_can_overrule_noisy_label():
    # One point inside blob 0 is (wrongly) labelled 1; with high alpha
    # the graph should overrule it -- the point of spreading vs
    # propagation's hard clamping.
    X, y, y_true = _blobs()
    y[:] = -1
    y[:30] = 0
    y[100:130] = 1
    y[1] = 1  # X[1] sits in blob 0, surrounded by 0-labelled points
    model = LabelSpreading(alpha=0.9, kernel="knn",
                           n_neighbors=7).fit(X, y)
    assert model.transduction_[1] == 0


def test_alpha_zero_keeps_given_labels_only():
    X, y, _ = _blobs()
    model = LabelSpreading(alpha=0.0, gamma=2.0).fit(X, y)
    labelled = y != -1
    assert np.array_equal(model.transduction_[labelled], y[labelled])
    # Unlabelled rows get no information -> uniform distribution.
    assert model.label_distributions_[~labelled] == pytest.approx(
        np.full((np.sum(~labelled), 2), 0.5))


def test_precomputed_affinity():
    # Two cliques of 5, weakly linked; label one node in each.
    W = np.zeros((10, 10))
    W[:5, :5] = 1.0
    W[5:, 5:] = 1.0
    W[4, 5] = W[5, 4] = 0.01
    y = np.array([0, -1, -1, -1, -1, -1, -1, -1, -1, 1])
    pred = LabelSpreading(alpha=0.8, kernel="precomputed").fit_predict(W, y)
    assert list(pred) == [0] * 5 + [1] * 5


def test_multiclass_and_noncontiguous_labels():
    rng = np.random.default_rng(1)
    X = np.vstack([rng.normal(c, 0.5, (60, 2))
                   for c in ([0, 0], [6, 0], [0, 6])])
    y_true = np.repeat([10, 20, 30], 60)
    y = np.full(180, -1)
    y[[0, 60, 120]] = [10, 20, 30]
    model = LabelSpreading(alpha=0.8, gamma=2.0).fit(X, y)
    assert list(model.classes_) == [10, 20, 30]
    assert np.mean(model.transduction_ == y_true) > 0.97


def test_converges_before_max_iter():
    X, y, _ = _blobs()
    model = LabelSpreading(alpha=0.5, gamma=2.0, max_iter=500).fit(X, y)
    assert model.n_iter_ < 500


def test_invalid_params_raise():
    with pytest.raises(ValueError, match="alpha"):
        LabelSpreading(alpha=1.0)
    with pytest.raises(ValueError, match="alpha"):
        LabelSpreading(alpha=-0.1)
    with pytest.raises(ValueError, match="kernel"):
        LabelSpreading(kernel="linear")
    with pytest.raises(ValueError, match="gamma"):
        LabelSpreading(gamma=0)


def test_invalid_labels_raise():
    X, y, _ = _blobs()
    with pytest.raises(ValueError, match="at least one labelled"):
        LabelSpreading().fit(X, np.full(len(y), -1))
    one_class = np.full(len(y), -1); one_class[0] = 0
    with pytest.raises(ValueError, match="at least 2 classes"):
        LabelSpreading().fit(X, one_class)
    with pytest.raises(ValueError, match="entries"):
        LabelSpreading().fit(X, y[:-1])


def test_invalid_affinity_raises():
    y = np.array([0, -1, 1])
    with pytest.raises(ValueError, match="square"):
        LabelSpreading(kernel="precomputed").fit(np.ones((3, 4)), y)
    W = np.eye(3); W[0, 1] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        LabelSpreading(kernel="precomputed").fit(W, y)


def test_knn_neighbors_too_large_raises():
    X, y, _ = _blobs(n=10)
    with pytest.raises(ValueError, match="n_neighbors"):
        LabelSpreading(kernel="knn", n_neighbors=20).fit(X, y)
