import numpy as np
import pytest
from binomial_nb.binomial_nb import BinomialNB


def make_binary(seed=0, n=600):
    rng = np.random.default_rng(seed)
    p = np.array([[0.8, 0.7, 0.2, 0.1, 0.5],
                  [0.1, 0.2, 0.8, 0.7, 0.4]])
    y = rng.integers(0, 2, n)
    X = (rng.random((n, 5)) < p[y]).astype(float)
    return X, y, p


def test_accuracy_binary():
    X, y, _ = make_binary()
    m = BinomialNB().fit(X[:400], y[:400])
    assert m.score(X[400:], y[400:]) > 0.85


def test_feature_prob_recovery():
    X, y, p = make_binary(n=4000)
    m = BinomialNB().fit(X, y)
    assert np.allclose(m.feature_prob_, p, atol=0.05)


def test_count_features_with_trials():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 800)
    probs = np.where(y[:, None] == 1, 0.75, 0.25)
    X = rng.binomial(10, np.broadcast_to(probs, (800, 4))).astype(float)
    m = BinomialNB(n_trials=10).fit(X[:600], y[:600])
    assert m.score(X[600:], y[600:]) > 0.9
    assert np.allclose(m.n_trials_, 10)


def test_inferred_trials_binary():
    X, y, _ = make_binary()
    m = BinomialNB().fit(X, y)
    assert np.allclose(m.n_trials_, 1.0)


def test_per_feature_trials():
    X, y, _ = make_binary()
    m = BinomialNB(n_trials=[1, 1, 1, 1, 1]).fit(X, y)
    assert m.score(X, y) > 0.85


def test_proba_rows_sum_to_one():
    X, y, _ = make_binary()
    proba = BinomialNB().fit(X, y).predict_proba(X[:20])
    assert proba.shape == (20, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all((proba >= 0) & (proba <= 1))


def test_predict_matches_proba_argmax():
    X, y, _ = make_binary()
    m = BinomialNB().fit(X, y)
    assert np.array_equal(m.predict(X), m.classes_[np.argmax(m.predict_proba(X), axis=1)])


def test_smoothing_keeps_probs_interior():
    X = np.array([[1.0, 0.0]] * 10 + [[0.0, 1.0]] * 10)
    y = np.array([0] * 10 + [1] * 10)
    m = BinomialNB(alpha=1.0).fit(X, y)
    assert np.all((m.feature_prob_ > 0) & (m.feature_prob_ < 1))
    assert np.all(np.isfinite(m.predict_proba(np.array([[1.0, 1.0]]))))


def test_string_labels():
    X, y, _ = make_binary()
    labels = np.where(y == 1, "spam", "ham")
    m = BinomialNB().fit(X, labels)
    assert set(m.predict(X[:5])) <= {"spam", "ham"}
    assert m.score(X, labels) > 0.85


def test_alpha_validation():
    with pytest.raises(ValueError, match="alpha"):
        BinomialNB(alpha=0)


def test_negative_counts_rejected():
    with pytest.raises(ValueError, match="non-negative"):
        BinomialNB().fit(np.array([[1.0, -1.0], [0.0, 1.0]]), np.array([0, 1]))


def test_count_above_trials_rejected():
    with pytest.raises(ValueError, match="n_trials"):
        BinomialNB(n_trials=1).fit(np.array([[2.0], [0.0]]), np.array([0, 1]))


def test_single_class_rejected():
    with pytest.raises(ValueError, match="two classes"):
        BinomialNB().fit(np.ones((4, 2)), np.zeros(4, dtype=int))


def test_shape_validation():
    with pytest.raises(ValueError):
        BinomialNB().fit(np.ones(4), np.array([0, 1, 0, 1]))
    with pytest.raises(ValueError):
        BinomialNB().fit(np.ones((4, 2)), np.array([0, 1]))


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        BinomialNB().predict(np.ones((2, 2)))
    X, y, _ = make_binary()
    m = BinomialNB().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 3)))
