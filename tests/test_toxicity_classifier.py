"""Tests for toxicity_classifier."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toxicity_classifier.model import ToxicityClassifier, DEFAULT_TRAIN_DATA


@pytest.fixture(scope="module")
def clf():
    return ToxicityClassifier.with_default_data()


def test_toxic_comment_detected(clf):
    result = clf.predict("you are a stupid idiot")
    assert result["label"] == "toxic"
    assert result["toxic_probability"] > 0.5
    assert result["severity"] > 0.5


def test_non_toxic_comment_detected(clf):
    result = clf.predict("thank you for the great help")
    assert result["label"] == "non-toxic"
    assert result["toxic_probability"] < 0.5


def test_threat_flagged(clf):
    result = clf.predict("i will kill you")
    assert result["label"] == "toxic"
    assert result["categories"]["threat"] is True
    assert "kill" in result["matched_words"]


def test_insult_flagged(clf):
    result = clf.predict("you are a dumb moron")
    assert result["categories"]["insult"] is True
    assert "moron" in result["matched_words"]


def test_profanity_flagged(clf):
    result = clf.predict("this is a damn stupid idea")
    assert result["categories"]["profanity"] is True
    assert "damn" in result["matched_words"]


def test_clean_text_has_no_flags(clf):
    result = clf.predict("have a lovely day")
    assert result["categories"] == {"insult": False, "profanity": False,
                                     "threat": False}
    assert result["matched_words"] == []


def test_probabilities_sum_to_one(clf):
    probs = clf.predict_proba("great work on the project team")
    assert probs["toxic"] + probs["non-toxic"] == pytest.approx(1.0)
    assert 0.0 <= probs["toxic"] <= 1.0


def test_empty_text_raises(clf):
    with pytest.raises(ValueError):
        clf.predict("")
    with pytest.raises(ValueError):
        clf.predict("   ")


def test_predict_before_fit_raises():
    clf = ToxicityClassifier()
    with pytest.raises(ValueError):
        clf.predict("hello world")


def test_fit_rejects_bad_label():
    clf = ToxicityClassifier()
    with pytest.raises(ValueError):
        clf.fit(["hello world"], ["maybe"])


def test_fit_rejects_mismatched_lengths():
    clf = ToxicityClassifier()
    with pytest.raises(ValueError):
        clf.fit(["hello world", "good day"], ["toxic"])


def test_training_set_accuracy_high(clf):
    correct = sum(clf.predict(text)["label"] == label
                  for text, label in DEFAULT_TRAIN_DATA)
    assert correct / len(DEFAULT_TRAIN_DATA) >= 0.9


def test_bad_alpha_raises():
    with pytest.raises(ValueError):
        ToxicityClassifier(alpha=0)
