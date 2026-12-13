"""Tests for kernel_ridge_classifier."""
import numpy as np
import pytest

from kernel_ridge_classifier.kernel_ridge_classifier import KernelRidgeClassifier


def blobs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(-2, 0.5, (n // 2, 2)), rng.normal(2, 0.5, (n // 2, 2))])
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    return X, y


def rings(n=300, seed=0):
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, n)
    rad = np.concatenate([rng.normal(1, 0.1, n // 2), rng.normal(2.5, 0.1, n - n // 2)])
    X = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
    return X, np.array([0] * (n // 2) + [1] * (n - n // 2))


def test_rbf_separates_rings():
    X, y = rings()
    clf = KernelRidgeClassifier(alpha=0.1).fit(X, y)
    assert clf.score(X, y) > 0.98


def test_linear_separates_blobs():
    X, y = blobs()
    clf = KernelRidgeClassifier(kernel="linear").fit(X, y)
    assert clf.score(X, y) > 0.98


def test_predict_scores_shape_and_argmax():
    X, y = blobs()
    clf = KernelRidgeClassifier().fit(X, y)
    scores = clf.predict_scores(X)
    assert scores.shape == (len(X), 2)
    assert np.array_equal(clf.classes_[np.argmax(scores, axis=1)], clf.predict(X))


def test_multiclass_string_labels():
    rng = np.random.default_rng(1)
    centers = {"a": (-3, 0), "b": (3, 0), "c": (0, 3)}
    X = np.vstack([rng.normal(c, 0.4, (40, 2)) for c in centers.values()])
    y = np.array([k for k in centers for _ in range(40)])
    clf = KernelRidgeClassifier(alpha=0.1).fit(X, y)
    assert list(clf.classes_) == ["a", "b", "c"]
    assert clf.score(X, y) > 0.97


def test_default_gamma():
    X, y = blobs()
    clf = KernelRidgeClassifier().fit(X, y)
    assert clf.gamma_ == pytest.approx(0.5)


def test_larger_alpha_shrinks_scores():
    X, y = blobs()
    small = KernelRidgeClassifier(alpha=0.01).fit(X, y).predict_scores(X)
    big = KernelRidgeClassifier(alpha=100.0).fit(X, y).predict_scores(X)
    assert np.abs(big).max() < np.abs(small).max()


def test_fit_returns_self():
    X, y = blobs()
    clf = KernelRidgeClassifier()
    assert clf.fit(X, y) is clf


def test_invalid_params():
    for kwargs in [
    {"alpha": 0}, {"alpha": -1}, {"kernel": "poly"}, {"gamma": 0}, {"gamma": -0.5},
]:
        with pytest.raises(ValueError):
            KernelRidgeClassifier(**kwargs)


def test_length_mismatch():
    X, y = blobs()
    with pytest.raises(ValueError, match="inconsistent lengths"):
        KernelRidgeClassifier().fit(X, y[:-1])


def test_single_class_rejected():
    X, _ = blobs()
    with pytest.raises(ValueError, match="at least two"):
        KernelRidgeClassifier().fit(X, np.zeros(len(X), dtype=int))


def test_non_finite_rejected():
    X, y = blobs()
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        KernelRidgeClassifier().fit(X, y)


def test_predict_before_fit():
    with pytest.raises(ValueError, match="not fitted"):
        KernelRidgeClassifier().predict(np.zeros((2, 2)))


def test_feature_mismatch_at_predict():
    X, y = blobs()
    clf = KernelRidgeClassifier().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        clf.predict(np.zeros((2, 3)))


def test_1d_X_rejected():
    with pytest.raises(ValueError, match="2-D"):
        KernelRidgeClassifier().fit(np.zeros(5), np.array([0, 1, 0, 1, 0]))
