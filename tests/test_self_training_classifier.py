import numpy as np
import pytest
from self_training_classifier.self_training import SelfTrainingClassifier


def make_data(seed=0, n=80, sep=3.5, n_labelled_per_class=5):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal([0, 0], 1, (n, 2)), rng.normal([sep, sep], 1, (n, 2))])
    y_true = np.array([0] * n + [1] * n)
    p = rng.permutation(len(y_true)); X, y_true = X[p], y_true[p]
    y = np.full(len(y_true), -1)
    idx = np.concatenate([np.flatnonzero(y_true == c)[:n_labelled_per_class] for c in (0, 1)])
    y[idx] = y_true[idx]
    return X, y, y_true


def test_learns_from_few_labels_centroid():
    X, y, y_true = make_data()
    m = SelfTrainingClassifier(base="centroid").fit(X, y)
    assert m.score(X, y_true) >= 0.95


def test_learns_from_few_labels_logistic():
    X, y, y_true = make_data()
    m = SelfTrainingClassifier(base="logistic", threshold=0.9).fit(X, y)
    assert m.score(X, y_true) >= 0.95


def test_pseudo_labels_added():
    X, y, _ = make_data()
    m = SelfTrainingClassifier().fit(X, y)
    assert m.n_labelled_ == 10
    assert m.n_pseudo_labelled_ > 0
    assert sum(m.pseudo_label_counts_) == m.n_pseudo_labelled_
    assert m.final_training_size_ == 10 + m.n_pseudo_labelled_


def test_x_unlabelled_argument():
    X, y, y_true = make_data()
    labelled = y != -1
    m = SelfTrainingClassifier().fit(X[labelled], y[labelled], X_unlabelled=X[~labelled])
    assert m.score(X, y_true) >= 0.95


def test_fully_labelled_data_still_works():
    X, _, y_true = make_data()
    m = SelfTrainingClassifier().fit(X, y_true)
    assert m.n_pseudo_labelled_ == 0 and m.score(X, y_true) >= 0.95


def test_high_threshold_adds_fewer_or_equal():
    X, y, _ = make_data(sep=2.0)
    loose = SelfTrainingClassifier(threshold=0.6).fit(X, y)
    strict = SelfTrainingClassifier(threshold=0.999).fit(X, y)
    assert strict.n_pseudo_labelled_ <= loose.n_pseudo_labelled_


def test_predict_proba_valid():
    X, y, _ = make_data()
    proba = SelfTrainingClassifier().fit(X, y).predict_proba(X)
    assert proba.shape == (len(y), 2) and np.allclose(proba.sum(axis=1), 1.0)


def test_multiclass():
    rng = np.random.default_rng(1)
    centres = [[0, 0], [4, 0], [2, 4]]
    X = np.vstack([rng.normal(c, 1, (50, 2)) for c in centres])
    y_true = np.array([0] * 50 + [1] * 50 + [2] * 50)
    y = np.full(len(y_true), -1)
    for c in range(3):
        idx = np.flatnonzero(y_true == c)[:4]; y[idx] = c
    m = SelfTrainingClassifier().fit(X, y)
    assert m.score(X, y_true) >= 0.9


def test_invalid_hyperparams():
    for kwargs in ({"base": "svm"}, {"threshold": 0}, {"threshold": 1.5}, {"max_iter": 0}):
        with pytest.raises(ValueError):
            SelfTrainingClassifier(**kwargs)


def test_no_labelled_data_raises():
    X, _, _ = make_data()
    with pytest.raises(ValueError):
        SelfTrainingClassifier().fit(X, np.full(len(X), -1))


def test_single_labelled_class_raises():
    X, y, _ = make_data()
    y = np.where(y == 1, -1, y)
    with pytest.raises(ValueError):
        SelfTrainingClassifier().fit(X, y)


def test_mixed_unlabelled_conventions_raise():
    X, y, _ = make_data()
    with pytest.raises(ValueError):
        SelfTrainingClassifier().fit(X, y, X_unlabelled=X[:5])


def test_predict_before_fit_and_wrong_features():
    X, y, _ = make_data()
    with pytest.raises(ValueError):
        SelfTrainingClassifier().predict(X)
    m = SelfTrainingClassifier().fit(X, y)
    with pytest.raises(ValueError):
        m.predict(np.zeros((2, 5)))
