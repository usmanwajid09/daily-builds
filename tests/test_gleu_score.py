"""Tests for gleu_score.gleu_score (GLEU from scratch)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from gleu_score.gleu_score import corpus_gleu, precision_recall, sentence_gleu

REF = "the cat is sitting on the mat"


def test_identical_scores_one():
    assert sentence_gleu(REF, REF) == pytest.approx(1.0)


def test_disjoint_scores_zero():
    assert sentence_gleu("dogs bark loudly at night", REF) == 0.0


def test_near_match_value():
    assert sentence_gleu("the cat is sitting on the rug", REF) \
        == pytest.approx(0.8182, abs=1e-4)


def test_ordering_near_beats_far():
    near = sentence_gleu("the cat is sitting on the rug", REF)
    far = sentence_gleu("the dog is running in the park", REF)
    assert 1.0 > near > far >= 0.0


def test_short_candidate_punished_through_recall():
    precision, recall = precision_recall("the cat", REF)
    assert precision == pytest.approx(1.0)
    assert recall < 0.2
    assert sentence_gleu("the cat", REF) == pytest.approx(recall)


def test_long_candidate_punished_through_precision():
    candidate = REF + " and then some more words here"
    precision, recall = precision_recall(candidate, REF)
    assert recall == pytest.approx(1.0)
    assert precision < 1.0
    assert sentence_gleu(candidate, REF) == pytest.approx(precision)


def test_repeated_word_clipping():
    # Clipping stops "the the the ..." from gaming the score.
    assert sentence_gleu("the the the the the the the", REF) < 0.2


def test_unigram_only_ignores_word_order():
    shuffled = "mat the on sitting is cat the"
    assert sentence_gleu(shuffled, REF, max_n=1) == pytest.approx(1.0)
    assert sentence_gleu(shuffled, REF) < 1.0


def test_precision_recall_identical():
    assert precision_recall(REF, REF) == (1.0, 1.0)


def test_corpus_perfect_scores_one():
    assert corpus_gleu([REF, "the dog runs"], [REF, "the dog runs"]) \
        == pytest.approx(1.0)


def test_corpus_mixed_between_zero_and_one():
    score = corpus_gleu([REF, "dogs bark loudly"], [REF, "the dog runs fast"])
    assert 0.0 < score < 1.0


def test_empty_text_raises():
    with pytest.raises(ValueError, match="candidate"):
        sentence_gleu("", REF)
    with pytest.raises(ValueError, match="reference"):
        sentence_gleu(REF, "  ")


def test_invalid_max_n_raises():
    with pytest.raises(ValueError, match="max_n"):
        sentence_gleu(REF, REF, max_n=0)


def test_non_string_raises():
    with pytest.raises(ValueError, match="must be a string"):
        sentence_gleu(None, REF)


def test_corpus_validation_raises():
    with pytest.raises(ValueError, match="equal length"):
        corpus_gleu([REF], [REF, REF])
    with pytest.raises(ValueError, match="at least one"):
        corpus_gleu([], [])
