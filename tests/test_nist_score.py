"""Tests for nist_score.nist_score (NIST from scratch)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from nist_score.nist_score import brevity_penalty, corpus_nist, sentence_nist

REF = "the cat is sitting on the warm mat"  # 8 words


def test_identical_scores_max_n():
    # Per-order ratios are summed, so a perfect match scores 5, not 1.
    assert sentence_nist(REF, REF) == pytest.approx(5.0)


def test_disjoint_scores_zero():
    assert sentence_nist("dogs bark loudly at night outside", REF) == 0.0


def test_near_match_value():
    score = sentence_nist("the cat is sitting on the warm rug", REF)
    assert score == pytest.approx(2.5217, abs=1e-3)


def test_ordering_identical_beats_near_beats_disjoint():
    identical = sentence_nist(REF, REF)
    near = sentence_nist("the cat is sitting on the warm rug", REF)
    disjoint = sentence_nist("dogs bark loudly at night outside", REF)
    assert identical > near > disjoint


def test_max_n_sets_perfect_score():
    assert sentence_nist(REF, REF, max_n=3) == pytest.approx(3.0)
    assert sentence_nist(REF, REF, max_n=1) == pytest.approx(1.0)


def test_short_identical_sentence_scores_its_length():
    # Orders longer than the sentence have no n-grams and contribute 0.
    assert sentence_nist("the cat sat", "the cat sat") == pytest.approx(3.0)


def test_short_candidate_heavily_penalised():
    assert sentence_nist("the cat", REF) < 0.1


def test_brevity_penalty_half_at_two_thirds_length():
    assert brevity_penalty(4, 6) == pytest.approx(0.5)
    assert brevity_penalty(2, 3) == pytest.approx(0.5)


def test_brevity_penalty_one_when_long_enough():
    assert brevity_penalty(6, 6) == pytest.approx(1.0)
    assert brevity_penalty(9, 6) == pytest.approx(1.0)


def test_brevity_penalty_decreases_as_candidate_shrinks():
    assert brevity_penalty(5, 6) > brevity_penalty(4, 6) \
        > brevity_penalty(3, 6) > 0.0


def test_repeated_common_word_scores_low():
    score = sentence_nist("the the the the the the the the", REF)
    near = sentence_nist("the cat is sitting on the warm rug", REF)
    assert 0.0 <= score < near


def test_corpus_perfect_scores_five():
    assert corpus_nist([REF, "the dog runs in the park today"],
                       [REF, "the dog runs in the park today"]) \
        == pytest.approx(5.0)


def test_corpus_mixed_between_zero_and_five():
    score = corpus_nist([REF, "dogs bark loudly at night"],
                        [REF, "the dog runs in the park"])
    assert 0.0 < score < 5.0


def test_empty_text_raises():
    with pytest.raises(ValueError, match="candidate"):
        sentence_nist("", REF)
    with pytest.raises(ValueError, match="reference"):
        sentence_nist(REF, "   ")


def test_invalid_max_n_and_lengths_raise():
    with pytest.raises(ValueError, match="max_n"):
        sentence_nist(REF, REF, max_n=0)
    with pytest.raises(ValueError, match="candidate_len"):
        brevity_penalty(0, 6)
    with pytest.raises(ValueError, match="reference_len"):
        brevity_penalty(6, -1)


def test_corpus_validation_raises():
    with pytest.raises(ValueError, match="equal length"):
        corpus_nist([REF], [REF, REF])
    with pytest.raises(ValueError, match="at least one"):
        corpus_nist([], [])
    with pytest.raises(ValueError, match="must be a string"):
        sentence_nist(None, REF)
