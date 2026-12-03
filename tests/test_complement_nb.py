"""Tests for complement_nb."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from complement_nb.model import (ComplementNB, make_synthetic_corpus,
                                 tokenize, CLASSES)


@pytest.fixture(scope="module")
def corpus():
    return make_synthetic_corpus()


@pytest.fixture(scope="module")
def clf(corpus):
    train_docs, train_labels, _, _ = corpus
    model = ComplementNB(alpha=1.0)
    model.fit(train_docs, train_labels)
    return model


def test_fit_predict_shapes(clf, corpus):
    _, _, test_docs, test_labels = corpus
    preds = clf.predict(test_docs)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(test_docs),)
    assert set(preds).issubset(set(CLASSES))
    proba = clf.predict_proba(test_docs)
    assert proba.shape == (len(test_docs), len(CLASSES))


def test_accuracy_on_synthetic_corpus(clf, corpus):
    train_docs, train_labels, test_docs, test_labels = corpus
    assert clf.score(train_docs, train_labels) >= 0.9
    assert clf.score(test_docs, test_labels) >= 0.9


def test_predict_proba_rows_sum_to_one(clf, corpus):
    _, _, test_docs, _ = corpus
    proba = clf.predict_proba(test_docs)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)


def test_predict_proba_agrees_with_predict(clf, corpus):
    _, _, test_docs, _ = corpus
    proba = clf.predict_proba(test_docs)
    preds = clf.predict(test_docs)
    assert list(preds) == list(clf.classes_[np.argmax(proba, axis=1)])


def test_unseen_words_handled_gracefully(clf):
    # Words never seen in training are ignored, not an error.
    preds = clf.predict(["zebra quantum blorp flibberty"])
    assert preds.shape == (1,)
    assert preds[0] in CLASSES
    proba = clf.predict_proba(["zebra quantum blorp flibberty"])
    assert np.allclose(proba.sum(axis=1), 1.0)
    # A doc mixing known and unseen words still uses the known ones.
    assert clf.predict(["goal striker zebra blorp"])[0] == "sports"


def test_known_words_classified_correctly(clf):
    assert clf.predict(["goal match player team victory"])[0] == "sports"
    assert clf.predict(["software algorithm database server code"])[0] \
        == "technology"
    assert clf.predict(["recipe chef oven bake delicious bread"])[0] \
        == "cooking"


def test_unfitted_predict_raises():
    model = ComplementNB()
    with pytest.raises(ValueError, match="not fitted"):
        model.predict(["goal match player"])
    with pytest.raises(ValueError, match="not fitted"):
        model.predict_proba(["goal match player"])
    with pytest.raises(ValueError, match="not fitted"):
        model.score(["goal match player"], ["sports"])


def test_invalid_alpha_raises():
    with pytest.raises(ValueError, match="alpha must be positive"):
        ComplementNB(alpha=0)
    with pytest.raises(ValueError, match="alpha must be positive"):
        ComplementNB(alpha=-1.0)
    with pytest.raises(ValueError, match="alpha must be a number"):
        ComplementNB(alpha="one")


def test_invalid_fit_prior_raises():
    with pytest.raises(ValueError, match="fit_prior must be a bool"):
        ComplementNB(fit_prior="yes")


def test_empty_documents_raise():
    model = ComplementNB()
    with pytest.raises(ValueError, match="must not be empty"):
        model.fit([], ["sports"])
    with pytest.raises(ValueError, match="must not be empty"):
        model.fit(["goal match", ""], ["sports", "sports"])


def test_mismatched_labels_raise():
    model = ComplementNB()
    with pytest.raises(ValueError, match="same length"):
        model.fit(["goal match", "code data"], ["sports"])


def test_single_class_raises():
    model = ComplementNB()
    with pytest.raises(ValueError, match="at least 2 classes"):
        model.fit(["goal match", "team score"], ["sports", "sports"])


def test_empty_predict_raises(clf):
    with pytest.raises(ValueError, match="must not be empty"):
        clf.predict([])
    with pytest.raises(ValueError, match="must not be empty"):
        clf.predict(["   "])


def test_count_matrix_fit():
    vocab = ["goal", "code", "recipe"]
    counts = np.array([[5.0, 0.0, 0.0],
                       [4.0, 0.0, 1.0],
                       [0.0, 5.0, 0.0],
                       [0.0, 4.0, 1.0],
                       [0.0, 0.0, 5.0],
                       [1.0, 0.0, 4.0]])
    labels = ["sports", "sports", "technology", "technology",
              "cooking", "cooking"]
    model = ComplementNB(alpha=1.0)
    model.fit(counts, labels, vocabulary=vocab)
    assert model.n_features_in_ == 3
    assert list(model.predict(counts)) == labels


def test_count_matrix_without_vocabulary_raises():
    model = ComplementNB()
    with pytest.raises(ValueError, match="vocabulary is required"):
        model.fit(np.array([[1.0, 0.0], [0.0, 1.0]]),
                  ["sports", "technology"])


def test_negative_counts_raise():
    model = ComplementNB()
    with pytest.raises(ValueError, match="non-negative"):
        model.fit(np.array([[1.0, -1.0], [0.0, 1.0]]),
                  ["sports", "technology"], vocabulary=["a", "b"])


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Goal! MATCH, player...") == ["goal", "match", "player"]


def test_with_default_data():
    model = ComplementNB.with_default_data()
    assert model.predict(["goal match player team"])[0] == "sports"
    assert model.n_features_in_ == len(model.vocabulary_) > 0
