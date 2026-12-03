import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Tests for elm_classifier."""
import numpy as np
import pytest

from elm_classifier.model import ELMClassifier, make_blobs


def _blobs(seed=42):
    X_train, y_train = make_blobs(n_per_class=100, std=0.8, seed=seed)
    X_test, y_test = make_blobs(n_per_class=40, std=0.8, seed=seed + 1)
    return X_train, y_train, X_test, y_test


@pytest.fixture
def fitted():
    X_train, y_train, _, _ = _blobs()
    return ELMClassifier(n_hidden=100, alpha=1.0, random_state=0).fit(
        X_train, y_train)


def test_fit_predict_shapes(fitted):
    X_train, y_train, X_test, _ = _blobs()
    assert fitted.beta_.shape == (100, 3)
    assert fitted.W_.shape == (2, 100)
    pred = fitted.predict(X_test)
    assert pred.shape == (120,)
    assert set(np.unique(pred)) <= {0, 1, 2}
    assert fitted.score(X_train, y_train) == pytest.approx(1.0)


def test_accuracy_on_easy_blobs(fitted):
    _, _, X_test, y_test = _blobs()
    assert fitted.score(X_test, y_test) >= 0.95


def test_predict_proba_rows_sum_to_one(fitted):
    _, _, X_test, _ = _blobs()
    proba = fitted.predict_proba(X_test)
    assert proba.shape == (120, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()
    # argmax of probabilities agrees with predict
    assert np.array_equal(np.argmax(proba, axis=1), fitted.predict(X_test))


def test_ridge_alpha_shrinks_readout():
    X_train, y_train, X_test, y_test = _blobs()
    small = ELMClassifier(n_hidden=100, alpha=0.01,
                          random_state=0).fit(X_train, y_train)
    large = ELMClassifier(n_hidden=100, alpha=1e6,
                          random_state=0).fit(X_train, y_train)
    assert np.linalg.norm(large.beta_) < np.linalg.norm(small.beta_)
    assert small.score(X_test, y_test) >= large.score(X_test, y_test)
    assert small.score(X_test, y_test) >= 0.95


def test_unfitted_predict_raises():
    clf = ELMClassifier()
    X, _ = make_blobs(n_per_class=5, seed=0)
    with pytest.raises(ValueError, match="not fitted"):
        clf.predict(X)
    with pytest.raises(ValueError, match="not fitted"):
        clf.predict_proba(X)
    with pytest.raises(ValueError, match="not fitted"):
        clf.score(X, np.zeros(len(X), dtype=int))


def test_fit_rejects_empty_data():
    clf = ELMClassifier()
    with pytest.raises(ValueError, match="not be empty"):
        clf.fit(np.empty((0, 2)), np.array([]))


def test_fit_rejects_mismatched_lengths():
    clf = ELMClassifier()
    X, y = make_blobs(n_per_class=5, seed=0)
    with pytest.raises(ValueError, match="same number of samples"):
        clf.fit(X, y[:-1])


def test_fit_rejects_bad_shapes():
    clf = ELMClassifier()
    with pytest.raises(ValueError, match="2-D"):
        clf.fit(np.zeros(10), np.zeros(10, dtype=int))
    with pytest.raises(ValueError, match="1-D"):
        clf.fit(np.zeros((10, 2)), np.zeros((10, 1), dtype=int))


def test_fit_rejects_single_class():
    clf = ELMClassifier()
    X, _ = make_blobs(n_per_class=10, seed=0)
    with pytest.raises(ValueError, match="at least 2 classes"):
        clf.fit(X, np.zeros(len(X), dtype=int))


def test_predict_rejects_wrong_feature_count(fitted):
    with pytest.raises(ValueError, match="3 features"):
        fitted.predict(np.zeros((5, 3)))


def test_invalid_hyperparams_raise():
    with pytest.raises(ValueError, match="n_hidden"):
        ELMClassifier(n_hidden=0)
    with pytest.raises(ValueError, match="alpha"):
        ELMClassifier(alpha=-1.0)
    with pytest.raises(ValueError, match="activation"):
        ELMClassifier(activation="swish")


def test_reproducible_with_same_seed():
    X_train, y_train, X_test, _ = _blobs()
    a = ELMClassifier(random_state=123).fit(X_train, y_train)
    b = ELMClassifier(random_state=123).fit(X_train, y_train)
    assert np.array_equal(a.predict(X_test), b.predict(X_test))
    c = ELMClassifier(random_state=999).fit(X_train, y_train)
    assert not np.array_equal(a.beta_, c.beta_)


def test_string_labels_and_other_activations():
    X_train, y_train, X_test, y_test = _blobs()
    labels = np.array(["a", "b", "c"])[y_train]
    for activation in ("sigmoid", "relu"):
        clf = ELMClassifier(n_hidden=100, activation=activation,
                            random_state=0).fit(X_train, labels)
        assert clf.score(X_test, np.array(["a", "b", "c"])[y_test]) >= 0.95
