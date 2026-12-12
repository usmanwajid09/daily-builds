import numpy as np
import pytest
from sgd_classifier_huber.sgd_classifier_huber import (
    SGDClassifierHuber, modified_huber_loss)


def make_blobs(seed=0, n=900, centers=((0, 0), (4, 4), (0, 4))):
    rng = np.random.default_rng(seed)
    centers = np.array(centers, dtype=float)
    y = rng.integers(0, len(centers), n)
    return centers[y] + rng.normal(0, 1.0, (n, 2)), y


def test_accuracy_multiclass():
    X, y = make_blobs()
    m = SGDClassifierHuber(max_iter=60).fit(X[:600], y[:600])
    assert m.score(X[600:], y[600:]) > 0.9


def test_accuracy_binary():
    X, y = make_blobs(centers=((0, 0), (3, 3)))
    m = SGDClassifierHuber(max_iter=60).fit(X[:600], y[:600])
    assert m.score(X[600:], y[600:]) > 0.92


def test_loss_decreases():
    X, y = make_blobs()
    m = SGDClassifierHuber(max_iter=50).fit(X, y)
    assert len(m.loss_history_) == 50
    assert m.loss_history_[-1] < m.loss_history_[0]


def test_modified_huber_values():
    z = np.array([2.0, 1.0, 0.0, -1.0, -2.0])
    assert np.allclose(modified_huber_loss(z), [0, 0, 1, 4, 8])


def test_proba_rows_sum_to_one_and_range():
    X, y = make_blobs()
    proba = SGDClassifierHuber(max_iter=40).fit(X, y).predict_proba(X[:30])
    assert proba.shape == (30, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all((proba >= 0) & (proba <= 1))


def test_predict_matches_decision_argmax():
    X, y = make_blobs()
    m = SGDClassifierHuber(max_iter=40).fit(X, y)
    assert np.array_equal(
        m.predict(X), m.classes_[np.argmax(m.decision_function(X), axis=1)])


def test_standardisation_stats():
    X, y = make_blobs()
    m = SGDClassifierHuber(max_iter=5).fit(X, y)
    assert np.allclose(m.mean_, X.mean(axis=0))
    assert np.allclose(m.scale_, X.std(axis=0))
    raw = SGDClassifierHuber(max_iter=5, standardize=False).fit(X, y)
    assert np.allclose(raw.mean_, 0) and np.allclose(raw.scale_, 1)


def test_constant_feature_does_not_crash():
    X, y = make_blobs()
    X = np.column_stack([X, np.full(len(X), 7.0)])
    m = SGDClassifierHuber(max_iter=50).fit(X, y)
    assert m.score(X, y) > 0.9 and np.all(np.isfinite(m.coef_))


def test_stronger_l2_shrinks_weights():
    X, y = make_blobs()
    weak = SGDClassifierHuber(alpha=0.0, max_iter=50).fit(X, y)
    strong = SGDClassifierHuber(alpha=0.1, max_iter=50).fit(X, y)
    assert np.linalg.norm(strong.coef_) < np.linalg.norm(weak.coef_)


def test_robust_to_outliers():
    X, y = make_blobs()
    X[:20] += np.random.default_rng(1).normal(0, 10, (20, 2))
    m = SGDClassifierHuber(max_iter=60).fit(X[:600], y[:600])
    assert m.score(X[600:], y[600:]) > 0.88


def test_deterministic_with_seed():
    X, y = make_blobs()
    a = SGDClassifierHuber(max_iter=30, random_state=7).fit(X, y)
    b = SGDClassifierHuber(max_iter=30, random_state=7).fit(X, y)
    assert np.allclose(a.coef_, b.coef_)


def test_string_labels():
    X, y = make_blobs(centers=((0, 0), (3, 3)))
    labels = np.where(y == 1, "yes", "no")
    m = SGDClassifierHuber(max_iter=50).fit(X, labels)
    assert set(m.predict(X[:10])) <= {"yes", "no"}
    assert m.score(X, labels) > 0.9


def test_invalid_params():
    for kwargs in ({"alpha": -1}, {"eta0": 0}, {"decay": -0.1},
                   {"max_iter": 0}):
        with pytest.raises(ValueError):
            SGDClassifierHuber(**kwargs)


def test_single_class_and_shape_validation():
    with pytest.raises(ValueError, match="two classes"):
        SGDClassifierHuber().fit(np.ones((4, 2)), np.zeros(4, int))
    with pytest.raises(ValueError):
        SGDClassifierHuber().fit(np.ones((4, 2)), np.array([0, 1]))
    with pytest.raises(ValueError, match="finite"):
        SGDClassifierHuber().fit(
            np.array([[np.inf, 1.0], [0.0, 1.0]]), np.array([0, 1]))


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        SGDClassifierHuber().predict(np.ones((2, 2)))
    X, y = make_blobs()
    m = SGDClassifierHuber(max_iter=5).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 4)))
