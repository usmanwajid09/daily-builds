import numpy as np
import pytest
from focal_loss_classifier.focal_loss import FocalLossClassifier, focal_loss


def make_data(seed=0, n0=90, n1=30, sep=2.5):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 1, (n0, 2)), rng.normal([sep, sep], 1, (n1, 2))])
    y = np.array([0] * n0 + [1] * n1)
    p = rng.permutation(len(y))
    return X[p], y[p]


def test_gamma_zero_is_weighted_cross_entropy():
    y = np.array([1, 0, 1]); p = np.array([0.8, 0.3, 0.6])
    expected = np.mean([-0.25 * np.log(0.8), -0.75 * np.log(0.7), -0.25 * np.log(0.6)])
    assert focal_loss(y, p, gamma=0, alpha=0.25) == pytest.approx(expected)


def test_focal_downweights_easy_examples():
    y = np.array([1]); p = np.array([0.99])
    assert focal_loss(y, p, gamma=2) < focal_loss(y, p, gamma=0) / 100


def test_hard_example_loss_stays_large():
    assert focal_loss(np.array([1]), np.array([0.1]), gamma=2) > 0.3


def test_high_accuracy_imbalanced():
    X, y = make_data()
    m = FocalLossClassifier(gamma=2, alpha=0.75).fit(X, y)
    assert m.score(X, y) >= 0.9
    assert np.mean(m.predict(X)[y == 1] == 1) >= 0.8  # minority recall


def test_predict_proba_valid():
    X, y = make_data()
    proba = FocalLossClassifier().fit(X, y).predict_proba(X)
    assert proba.shape == (len(y), 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_loss_decreases():
    X, y = make_data()
    m = FocalLossClassifier().fit(X, y)
    assert m.loss_history_[-1] < m.loss_history_[0]


def test_multiclass():
    rng = np.random.default_rng(1)
    centres = [[0, 0], [4, 0], [2, 4]]
    X = np.vstack([rng.normal(c, 1, (40, 2)) for c in centres])
    y = np.array([0] * 40 + [1] * 40 + [2] * 40)
    m = FocalLossClassifier(alpha=0.5).fit(X, y)
    assert m.score(X, y) >= 0.9
    assert np.allclose(m.predict_proba(X).sum(axis=1), 1.0)


def test_balanced_data_gamma_zero_works():
    X, y = make_data(n0=60, n1=60, sep=3.0)
    assert FocalLossClassifier(gamma=0, alpha=0.5).fit(X, y).score(X, y) >= 0.95


def test_predict_matches_proba_argmax():
    X, y = make_data()
    m = FocalLossClassifier().fit(X, y)
    assert np.array_equal(m.predict(X), m.classes_[np.argmax(m.predict_proba(X), axis=1)])


def test_invalid_hyperparams():
    for kwargs in ({"gamma": -1}, {"alpha": 1.5}, {"alpha": -0.1},
                   {"learning_rate": 0}, {"n_epochs": 0}):
        with pytest.raises(ValueError):
            FocalLossClassifier(**kwargs)


def test_focal_loss_input_validation():
    with pytest.raises(ValueError):
        focal_loss(np.array([1, 0]), np.array([0.5]))
    with pytest.raises(ValueError):
        focal_loss(np.array([1]), np.array([0.5]), gamma=-1)


def test_invalid_training_inputs():
    X, y = make_data()
    with pytest.raises(ValueError):
        FocalLossClassifier().fit(X, y[:-1])
    with pytest.raises(ValueError):
        FocalLossClassifier().fit(X, np.zeros(len(y), dtype=int))
    with pytest.raises(ValueError):
        FocalLossClassifier().fit(np.full_like(X, np.inf), y)


def test_predict_before_fit_and_wrong_features():
    X, y = make_data()
    with pytest.raises(ValueError):
        FocalLossClassifier().predict(X)
    m = FocalLossClassifier(n_epochs=5).fit(X, y)
    with pytest.raises(ValueError):
        m.predict_proba(np.zeros((2, 7)))
