"""Tests for rouge_score.rouge (ROUGE-1/2/L from scratch)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from rouge_score.rouge import rouge_l, rouge_n, rouge_scores

REF = "the cat sat on the mat and slept all afternoon"


def test_perfect_match_scores_one():
    scores = rouge_scores(REF, REF)
    for name in ("rouge-1", "rouge-2", "rouge-l"):
        assert scores[name] == {"precision": 1.0, "recall": 1.0, "f1": 1.0}


def test_rouge1_good_summary():
    # "the cat sat on the mat": all 6 candidate words are in the reference.
    result = rouge_n("the cat sat on the mat", REF, n=1)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(6 / 10)
    assert result["f1"] == pytest.approx(0.75)


def test_rouge2_good_summary():
    # 5 candidate bigrams, all present in the reference's 9 bigrams.
    result = rouge_n("the cat sat on the mat", REF, n=2)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(5 / 9)
    assert result["f1"] == pytest.approx(0.7142857)


def test_no_overlap_scores_zero():
    result = rouge_scores("dogs bark loudly at night", REF)
    for name in ("rouge-1", "rouge-2", "rouge-l"):
        assert result[name] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}


def test_rouge_l_rewards_order():
    # Same words, shuffled: ROUGE-1 is unchanged but ROUGE-L drops.
    ordered = rouge_l("the cat sat on the mat", REF)
    shuffled = rouge_l("mat the on sat cat the", REF)
    assert ordered["f1"] > shuffled["f1"]
    assert shuffled["f1"] > 0.0


def test_rouge_l_single_word():
    result = rouge_l("cat", REF)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1 / 10)


def test_repeated_word_clipped():
    # "the" appears twice in the reference, so 5 copies clip to 2.
    result = rouge_n("the the the the the", REF, n=1)
    assert result["precision"] == pytest.approx(2 / 5)
    assert result["recall"] == pytest.approx(2 / 10)


def test_extra_words_hurt_precision_not_recall():
    short = rouge_n("the cat sat", REF, n=1)
    long = rouge_n("the cat sat plus some extra words here", REF, n=1)
    assert long["recall"] == short["recall"]
    assert long["precision"] < short["precision"]


def test_rouge_scores_keys():
    scores = rouge_scores("the cat", REF)
    assert set(scores) == {"rouge-1", "rouge-2", "rouge-l"}
    for value in scores.values():
        assert set(value) == {"precision", "recall", "f1"}


def test_empty_text_raises():
    with pytest.raises(ValueError, match="at least one token"):
        rouge_n("", REF)
    with pytest.raises(ValueError, match="at least one token"):
        rouge_l("the cat", "   ")


def test_non_string_raises():
    with pytest.raises(TypeError):
        rouge_n(42, REF)


def test_invalid_n_raises():
    with pytest.raises(ValueError, match="n must be >= 1"):
        rouge_n("the cat", REF, n=0)
