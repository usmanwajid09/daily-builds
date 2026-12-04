"""Tests for bleu_score.bleu (BLEU from scratch)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from bleu_score.bleu import (
    brevity_penalty,
    corpus_bleu,
    modified_precision,
    sentence_bleu,
    tokenize,
)

REF = "the cat is on the mat"


def test_perfect_match_scores_one():
    assert sentence_bleu(REF, REF) == pytest.approx(1.0)


def test_repeated_word_candidate_scores_zero():
    # Clipping stops "the the the ..." from gaming unigram precision,
    # and there are no matching bigrams, so BLEU is 0.
    assert sentence_bleu("the the the the the the the", REF) == 0.0


def test_good_beats_bad():
    good = sentence_bleu("the cat is on the mat", REF)
    bad = sentence_bleu("the dog runs in the park", REF)
    assert good > bad
    assert bad == 0.0  # no bigram overlap at all


def test_partial_match_between_zero_and_one():
    score = sentence_bleu("the cat is on the rug", REF)
    assert 0.0 < score < 1.0


def test_short_candidate_penalised():
    # "the cat" matches perfectly on n-grams but is too short, so the
    # brevity penalty (and missing higher n-grams) pull it below 1.
    assert sentence_bleu("the cat", REF) < sentence_bleu(REF, REF)
    assert sentence_bleu("the cat", REF) == 0.0  # no 3-/4-gram overlap


def test_multiple_references():
    score = sentence_bleu("the cat sits on the mat",
                          [REF, "the cat sits on the mat"])
    assert score == pytest.approx(1.0)


def test_unigram_only_weights():
    # With only unigram weight, a candidate sharing all its words scores 1
    # even if word order differs.
    assert sentence_bleu("mat the on is cat the", REF,
                         weights=(1.0,)) == pytest.approx(1.0)


def test_modified_precision_clipping():
    # "the" appears twice in the reference, so 7 copies clip to 2 of 7.
    assert modified_precision(tokenize("the " * 7), [tokenize(REF)], 1) == \
        pytest.approx(2 / 7)


def test_brevity_penalty_values():
    assert brevity_penalty(6, 6) == pytest.approx(1.0)
    assert brevity_penalty(8, 6) == pytest.approx(1.0)
    assert brevity_penalty(3, 6) == pytest.approx(0.36787944117144233)
    assert brevity_penalty(0, 6) == 0.0


def test_corpus_bleu_perfect():
    assert corpus_bleu([REF, "the dog runs"],
                       [REF, "the dog runs"]) == pytest.approx(1.0)


def test_corpus_bleu_partial():
    score = corpus_bleu(["the cat is on the mat", "the dog runs"],
                        [REF, "the dog runs in the park"])
    assert 0.0 < score < 1.0


def test_corpus_length_mismatch_raises():
    with pytest.raises(ValueError, match="same length"):
        corpus_bleu(["a b"], [REF, REF])


def test_empty_candidate_raises():
    with pytest.raises(ValueError, match="at least one token"):
        sentence_bleu("   ", REF)


def test_empty_references_raises():
    with pytest.raises(ValueError, match="at least one reference"):
        sentence_bleu(REF, [])


def test_non_string_raises():
    with pytest.raises(TypeError):
        sentence_bleu(123, REF)


def test_bad_weights_raise():
    with pytest.raises(ValueError, match="sum to 1.0"):
        sentence_bleu(REF, REF, weights=(0.5, 0.5, 0.5))
