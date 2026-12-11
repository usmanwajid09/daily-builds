import numpy as np
import pytest
from label_powerset_classifier.label_powerset_classifier import (
    LabelPowersetClassifier)


def make_data(seed=0, n=600):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y0 = (X[:, 0] + rng.normal(0, 0.4, n) > 0).astype(float)
    y1 = (X[:, 1] + 1.5 * (2 * y0 - 1) + rng.normal(0, 0.4, n) > 0).astype(float)
    y2 = (-X[:, 0] + X[:, 2] + rng.normal(0, 0.4, n) > 0).astype(float)
    return X, np.column_stack([y0, y1, y2])


def test_subset_accuracy():
    X, Y = make_data()
    m = LabelPowersetClassifier().fit(X[:400], Y[:400])
    assert m.score(X[400:], Y[400:]) > 0.65


def test_hamming_loss_low():
    X, Y = make_data()
    m = LabelPowersetClassifier().fit(X[:400], Y[:400])
    assert m.hamming_loss(X[400:], Y[400:]) < 0.15


def test_classes_are_unique_combinations():
    X, Y = make_data()
    m = LabelPowersetClassifier().fit(X, Y)
    assert m.classes_.shape[1] == 3
    assert len(m.classes_) == len(np.unique(Y.astype(int), axis=0))
    assert m.n_labels_ == 3


def test_predictions_are_seen_combinations():
    X, Y = make_data()
    m = LabelPowersetClassifier().fit(X[:400], Y[:400])
    seen = {tuple(row) for row in m.classes_.tolist()}
    for row in m.predict(X[400:]).tolist():
        assert tuple(row) in seen


def test_proba_shape_and_sums():
    X, Y = make_data()
    m = LabelPowersetClassifier().fit(X, Y)
    proba = m.predict_proba(X[:11])
    assert proba.shape == (11, len(m.classes_))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_label_proba_marginals():
    X, Y = make_data()
    m = LabelPowersetClassifier().fit(X, Y)
    lp = m.label_proba(X[:11])
    assert lp.shape == (11, 3)
    assert np.all((lp >= 0) & (lp <= 1))
    assert np.allclose(lp, m.predict_proba(X[:11]) @ m.classes_)


def test_predict_shape_and_binary():
    X, Y = make_data()
    pred = LabelPowersetClassifier().fit(X, Y).predict(X[:9])
    assert pred.shape == (9, 3)
    assert set(np.unique(pred)) <= {0, 1}


def test_single_combination():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    Y = np.tile([1.0, 0.0], (50, 1))
    m = LabelPowersetClassifier().fit(X, Y)
    assert len(m.classes_) == 1
    assert np.all(m.predict(X) == Y)
    assert m.score(X, Y) == 1.0


def test_scale_invariance():
    X, Y = make_data()
    a = LabelPowersetClassifier().fit(X[:400], Y[:400])
    b = LabelPowersetClassifier().fit(X[:400] * 100.0, Y[:400])
    assert b.score(X[400:] * 100.0, Y[400:]) > 0.65
    assert a.score(X[400:], Y[400:]) > 0.65


def test_param_validation():
    with pytest.raises(ValueError, match="alpha"):
        LabelPowersetClassifier(alpha=-1)
    with pytest.raises(ValueError, match="lr"):
        LabelPowersetClassifier(lr=0)
    with pytest.raises(ValueError, match="max_iter"):
        LabelPowersetClassifier(max_iter=0)


def test_non_binary_Y_rejected():
    X, Y = make_data()
    Y[0, 0] = 0.5
    with pytest.raises(ValueError, match="binary"):
        LabelPowersetClassifier().fit(X, Y)


def test_shape_validation():
    X, Y = make_data()
    with pytest.raises(ValueError):
        LabelPowersetClassifier().fit(X, Y[:, 0])
    with pytest.raises(ValueError):
        LabelPowersetClassifier().fit(X, Y[:-1])


def test_predict_before_fit_and_wrong_features():
    with pytest.raises(ValueError, match="not fitted"):
        LabelPowersetClassifier().predict(np.ones((2, 4)))
    X, Y = make_data()
    m = LabelPowersetClassifier().fit(X, Y)
    with pytest.raises(ValueError, match="features"):
        m.predict(np.ones((2, 3)))


def test_score_wrong_label_count():
    X, Y = make_data()
    m = LabelPowersetClassifier().fit(X, Y)
    with pytest.raises(ValueError, match="labels"):
        m.score(X, np.column_stack([Y, Y[:, 0]]))
