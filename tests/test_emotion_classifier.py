"""Tests for emotion_classifier.model (joy/anger/sadness/fear)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from emotion_classifier.model import (
    EMOTIONS,
    EmotionClassifier,
    evaluate,
    lexicon_scores,
    tokenize,
    train_default,
)


def test_tokenize_lowercases():
    assert tokenize("I Am HAPPY!") == ["i", "am", "happy"]


def test_tokenize_rejects_empty():
    with pytest.raises(ValueError):
        tokenize("")


def test_lexicon_scores_count_emotion_words():
    scores = lexicon_scores("happy and delighted, what a wonderful day")
    assert scores["joy"] == 3
    assert scores["anger"] == 0


def test_lexicon_scores_empty_for_neutral_text():
    scores = lexicon_scores("the quick brown fox")
    assert all(value == 0 for value in scores.values())


def test_default_classifier_detects_joy():
    clf = train_default()
    assert clf.predict("I am so happy and thrilled today") == "joy"


def test_default_classifier_detects_anger():
    clf = train_default()
    assert clf.predict("I am furious and angry about this insult") == "anger"


def test_default_classifier_detects_sadness():
    clf = train_default()
    assert clf.predict("I feel sad and lonely and want to cry") == "sadness"


def test_default_classifier_detects_fear():
    clf = train_default()
    assert clf.predict("I am scared and afraid of the dark") == "fear"


def test_held_out_accuracy_is_high():
    assert evaluate() == 1.0


def test_predict_proba_sums_to_one():
    clf = train_default()
    proba = clf.predict_proba("I feel happy and joyful")
    assert abs(sum(proba.values()) - 1.0) < 1e-9
    assert set(proba) == set(EMOTIONS)


def test_predict_before_fit_raises():
    with pytest.raises(ValueError):
        EmotionClassifier().predict("hello there")


def test_fit_rejects_unknown_emotion():
    with pytest.raises(ValueError):
        EmotionClassifier().fit(["hello world"], ["surprise"])


def test_fit_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        EmotionClassifier().fit(["hello world"], ["joy", "fear"])
