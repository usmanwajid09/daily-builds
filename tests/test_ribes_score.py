"""Tests for ribes_score.ribes_score (RIBES from scratch)."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from ribes_score.ribes_score import corpus_ribes, kendall_tau, sentence_ribes

REF = "the cat sat on a mat"  # 6 distinct words


def test_identical_scores_one():
    assert sentence_ribes(REF, REF) == pytest.approx(1.0)


def test_disjoint_scores_zero():
    assert sentence_ribes("dogs bark loudly at night", REF) == 0.0


def test_fully_reversed_scores_zero():
    assert sentence_ribes("mat a on sat cat the", REF) == pytest.approx(0.0)


def test_near_match_value():
    # 5 of 6 words matched, in order, same length: precision 5/6.
    assert sentence_ribes("the cat sat on a rug", REF) == pytest.approx(5 / 6)


def test_swapped_phrases_between():
    score = sentence_ribes("on a mat the cat sat", REF)
    assert score == pytest.approx(0.4)
    assert 0.0 < score < 1.0


def test_ordering_identical_near_swapped_reversed():
    identical = sentence_ribes(REF, REF)
    near = sentence_ribes("the cat sat on a rug", REF)
    swapped = sentence_ribes("on a mat the cat sat", REF)
    reversed_score = sentence_ribes("mat a on sat cat the", REF)
    assert identical > near > swapped > reversed_score


def test_kendall_tau_extremes():
    assert kendall_tau([0, 1, 2, 3]) == pytest.approx(1.0)
    assert kendall_tau([3, 2, 1, 0]) == pytest.approx(-1.0)
    assert kendall_tau([2]) == pytest.approx(1.0)


def test_kendall_tau_one_swap():
    # 5 concordant pairs, 1 discordant: tau = 4/6.
    assert kendall_tau([0, 2, 1, 3]) == pytest.approx(4 / 6)


def test_short_candidate_brevity_penalty():
    # Both words match in order, but BP = exp(1 - 6/2) applies.
    assert sentence_ribes("the cat", REF) == pytest.approx(math.exp(-2))


def test_extra_unmatched_word_hurts_precision():
    assert sentence_ribes(REF + " today", REF) == pytest.approx(6 / 7)


def test_single_matched_word():
    # One match: tau factor 1, precision 1/2, BP exp(1 - 6/2).
    assert sentence_ribes("cat xyz", REF) == pytest.approx(0.5 * math.exp(-2))


def test_case_insensitive():
    assert sentence_ribes("THE CAT SAT ON A MAT", REF) == pytest.approx(1.0)


def test_corpus_perfect_scores_one():
    assert corpus_ribes([REF, "the dog runs"], [REF, "the dog runs"]) \
        == pytest.approx(1.0)


def test_corpus_is_sentence_mean():
    score = corpus_ribes([REF, "dogs bark loudly"], [REF, REF])
    assert score == pytest.approx(0.5)


def test_empty_text_raises():
    with pytest.raises(ValueError, match="candidate"):
        sentence_ribes("", REF)
    with pytest.raises(ValueError, match="reference"):
        sentence_ribes(REF, "   ")


def test_validation_raises():
    with pytest.raises(ValueError, match="equal length"):
        corpus_ribes([REF], [REF, REF])
    with pytest.raises(ValueError, match="at least one"):
        corpus_ribes([], [])
    with pytest.raises(ValueError, match="only numbers"):
        kendall_tau([0, "one", 2])
    with pytest.raises(ValueError, match="must be a string"):
        sentence_ribes(None, REF)
