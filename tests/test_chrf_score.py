"""Tests for chrf_score.chrf_score (chrF / chrF++ from scratch)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from chrf_score.chrf_score import char_ngrams, corpus_chrf, sentence_chrf

REF = "the cat is sitting on the mat"


def test_identical_scores_one():
    assert sentence_chrf(REF, REF) == pytest.approx(1.0)


def test_disjoint_scores_zero():
    assert sentence_chrf("zzzzz qqqqq xxxxx", REF) == 0.0


def test_ordering_near_beats_far():
    near = sentence_chrf("the cat is sitting on the rug", REF)
    farther = sentence_chrf("the cat is sits on the mat", REF)
    assert 1.0 > near > farther > 0.0


def test_partial_match_between_zero_and_one():
    score = sentence_chrf("the dog is sitting on the mat", REF)
    assert 0.0 < score < 1.0


def test_chrfpp_identical_and_differs_from_chrf():
    candidate = "the cat is sits on the mat"
    assert sentence_chrf(REF, REF, word_order=2) == pytest.approx(1.0)
    assert sentence_chrf(candidate, REF, word_order=2) != pytest.approx(
        sentence_chrf(candidate, REF))


def test_beta_weights_recall():
    # Short candidate: precision high, recall low, so a larger beta
    # (more recall weight) must pull the score down.
    short = "the cat"
    assert sentence_chrf(short, REF, beta=2.0) < sentence_chrf(
        short, REF, beta=0.5)


def test_char_order_one_ignores_order():
    assert sentence_chrf("abc", "cba", char_order=1) == pytest.approx(1.0)
    assert sentence_chrf("abc", "cba") < 1.0


def test_whitespace_is_removed():
    assert sentence_chrf("the cat", "thecat") == pytest.approx(1.0)


def test_case_sensitive():
    score = sentence_chrf("Cat", "cat")
    assert 0.0 < score < 1.0


def test_char_ngrams_counts():
    counts = char_ngrams("aab", 2)
    assert counts["aa"] == 1 and counts["ab"] == 1


def test_corpus_perfect_scores_one():
    assert corpus_chrf([REF, "the dog runs"], [REF, "the dog runs"]) \
        == pytest.approx(1.0)


def test_corpus_mixed_between_zero_and_one():
    score = corpus_chrf([REF, "zzzzz qqqqq"], [REF, "the dog runs in the park"])
    assert 0.0 < score < 1.0


def test_empty_candidate_raises():
    with pytest.raises(ValueError, match="candidate"):
        sentence_chrf("   ", REF)


def test_empty_reference_raises():
    with pytest.raises(ValueError, match="reference"):
        sentence_chrf(REF, "")


def test_invalid_parameters_raise():
    with pytest.raises(ValueError, match="char_order"):
        sentence_chrf(REF, REF, char_order=0)
    with pytest.raises(ValueError, match="word_order"):
        sentence_chrf(REF, REF, word_order=-1)
    with pytest.raises(ValueError, match="beta"):
        sentence_chrf(REF, REF, beta=0)


def test_corpus_validation_raises():
    with pytest.raises(ValueError, match="equal length"):
        corpus_chrf([REF], [REF, REF])
    with pytest.raises(ValueError, match="at least one"):
        corpus_chrf([], [])
    with pytest.raises(ValueError, match="must be a string"):
        sentence_chrf(None, REF)
