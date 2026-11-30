"""Tests for spam_classifier.model (Naive Bayes spam/ham)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from spam_classifier.model import (
    TEST_SET,
    TRAIN_SET,
    SpamClassifier,
    evaluate,
    tokenize,
    train_default,
)


def test_tokenize_splits_words():
    assert tokenize("Free CASH prize!") == ["free", "cash", "prize"]


def test_tokenize_rejects_non_string():
    with pytest.raises(TypeError):
        tokenize(None)


def test_default_classifier_detects_spam():
    clf = train_default()
    assert clf.predict("You have won a free cash prize, click now") == "spam"


def test_default_classifier_detects_ham():
    clf = train_default()
    assert clf.predict("See you at the meeting tomorrow morning") == "ham"


def test_held_out_accuracy_is_high():
    assert evaluate() >= 0.875


def test_predict_proba_sums_to_one():
    clf = train_default()
    proba = clf.predict_proba("free prize click now")
    assert abs(sum(proba.values()) - 1.0) < 1e-9
    assert proba["spam"] > proba["ham"]


def test_predict_before_fit_raises():
    with pytest.raises(ValueError):
        SpamClassifier().predict("hello there")


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        SpamClassifier().fit(["hello world"], ["ham", "spam"])


def test_fit_rejects_unknown_label():
    with pytest.raises(ValueError):
        SpamClassifier().fit(["hello world"], ["maybe"])


def test_fit_rejects_empty_training_data():
    with pytest.raises(ValueError):
        SpamClassifier().fit([], [])


def test_accuracy_rejects_mismatched_lengths():
    clf = train_default()
    with pytest.raises(ValueError):
        clf.accuracy(["hello world"], ["ham", "spam"])


def test_accuracy_on_training_set():
    clf = train_default()
    acc = clf.accuracy(
        [msg for msg, _ in TRAIN_SET], [label for _, label in TRAIN_SET]
    )
    assert acc == 1.0
