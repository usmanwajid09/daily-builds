"""Tests for ter_score.ter_score (Translation Edit Rate from scratch)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from ter_score.ter_score import corpus_ter, edit_distance, sentence_ter

REF = "the cat sat on the mat"  # 6 words


def test_identical_scores_zero():
    assert sentence_ter(REF, REF) == 0.0


def test_one_substitution():
    assert sentence_ter("the cat sat on the rug", REF) == pytest.approx(1 / 6)


def test_disjoint_same_length_scores_one():
    assert sentence_ter("dogs bark loudly at night now", REF) == pytest.approx(1.0)


def test_empty_candidate_scores_one():
    # Insert every reference word: 6 edits / 6 reference words.
    assert sentence_ter("", REF) == pytest.approx(1.0)


def test_extra_word_is_one_insertion():
    assert sentence_ter(REF + " today", REF) == pytest.approx(1 / 6)


def test_missing_word_is_one_deletion():
    assert sentence_ter("cat sat on the mat", REF) == pytest.approx(1 / 6)


def test_block_shift_costs_one_edit():
    swapped = "on the mat the cat sat"
    assert sentence_ter(swapped, REF) == pytest.approx(1 / 6)
    # Without shifts the same candidate needs an edit per word.
    assert sentence_ter(swapped, REF, allow_shifts=False) == pytest.approx(1.0)


def test_ordering_lower_is_better():
    identical = sentence_ter(REF, REF)
    near = sentence_ter("the cat sat on the rug", REF)
    disjoint = sentence_ter("dogs bark loudly at night now", REF)
    assert identical < near < disjoint


def test_edit_distance_known_values():
    assert edit_distance(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert edit_distance(["a", "b", "c"], ["a", "x", "c", "d"]) == 2
    assert edit_distance([], ["a", "b"]) == 2
    assert edit_distance(["a", "b"], []) == 2


def test_case_insensitive():
    assert sentence_ter("THE CAT SAT ON THE MAT", REF) == 0.0


def test_long_disjoint_candidate_exceeds_one():
    candidate = "one two three four five six seven eight nine ten eleven twelve"
    assert sentence_ter(candidate, REF) == pytest.approx(2.0)


def test_corpus_perfect_scores_zero():
    assert corpus_ter([REF, "the dog runs"], [REF, "the dog runs"]) == 0.0


def test_corpus_pools_edits_not_sentence_mean():
    # 1 edit over 6 + 3 = 9 reference words, not mean(0, 1/3).
    score = corpus_ter([REF, "the dog runs"], [REF, "the dog walks"])
    assert score == pytest.approx(1 / 9)


def test_empty_reference_raises():
    with pytest.raises(ValueError, match="reference"):
        sentence_ter(REF, "   ")


def test_non_string_raises():
    with pytest.raises(ValueError, match="candidate must be a string"):
        sentence_ter(None, REF)
    with pytest.raises(ValueError, match="must be a list"):
        edit_distance("abc", ["a"])


def test_corpus_validation_raises():
    with pytest.raises(ValueError, match="equal length"):
        corpus_ter([REF], [REF, REF])
    with pytest.raises(ValueError, match="at least one"):
        corpus_ter([], [])
