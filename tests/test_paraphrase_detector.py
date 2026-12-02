"""Tests for paraphrase_detector."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from paraphrase_detector.model import ParaphraseDetector, tokenize


def test_identical_texts_score_near_one():
    detector = ParaphraseDetector()
    result = detector.compare("the cat sat on the mat", "the cat sat on the mat")
    assert result["combined_score"] == pytest.approx(1.0)
    assert result["is_paraphrase"] is True
    assert result["verdict"] == "paraphrase"


def test_unrelated_texts_score_low():
    detector = ParaphraseDetector()
    result = detector.compare("the cat sat on the mat",
                              "quantum computers use qubits and superposition")
    assert result["combined_score"] < 0.25
    assert result["is_paraphrase"] is False
    assert result["verdict"] == "not a paraphrase"


def test_reordered_words_still_paraphrase():
    detector = ParaphraseDetector()
    result = detector.compare("the dog chased the cat quickly",
                              "quickly the cat was chased by the dog")
    assert result["is_paraphrase"] is True


def test_partial_overlap_is_not_paraphrase():
    detector = ParaphraseDetector()
    result = detector.compare("the cat sat on the mat",
                              "the dog barked at the moon all night")
    assert result["combined_score"] < 0.40
    assert result["is_paraphrase"] is False


def test_empty_text_raises():
    detector = ParaphraseDetector()
    with pytest.raises(ValueError):
        detector.compare("", "some words here")
    with pytest.raises(ValueError):
        detector.compare("some words here", "   ")


def test_non_string_raises():
    detector = ParaphraseDetector()
    with pytest.raises(ValueError):
        detector.compare(123, "some words")
    with pytest.raises(ValueError):
        tokenize(None)


def test_bad_threshold_raises():
    with pytest.raises(ValueError):
        ParaphraseDetector(threshold=1.5)
    with pytest.raises(ValueError):
        ParaphraseDetector(threshold=0)


def test_bad_weights_raise():
    with pytest.raises(ValueError):
        ParaphraseDetector(weights=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        ParaphraseDetector(weights=(0.5, 0.5))


def test_fit_uses_corpus_idf():
    detector = ParaphraseDetector()
    detector.fit(["the cat sat", "the dog barked", "quantum physics rules"])
    assert detector._fitted is True
    assert len(detector.idf) > 0
    result = detector.compare("the cat sat", "the cat sat")
    assert result["combined_score"] == pytest.approx(1.0)


def test_fit_rejects_empty_corpus():
    detector = ParaphraseDetector()
    with pytest.raises(ValueError):
        detector.fit([])
    with pytest.raises(ValueError):
        detector.fit(["ok text", ""])


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Hello, WORLD! It's 2026.") == [
        "hello", "world", "it's", "2026"]


def test_report_keys_present():
    detector = ParaphraseDetector()
    result = detector.compare("a b c d", "a b c e")
    assert set(result) == {"tfidf_cosine", "token_overlap", "word_order",
                           "combined_score", "is_paraphrase", "verdict"}
    for key in ("tfidf_cosine", "token_overlap", "word_order", "combined_score"):
        assert 0.0 <= result[key] <= 1.0
