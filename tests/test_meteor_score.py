"""Tests for meteor_score.meteor."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from meteor_score.meteor import corpus_meteor, meteor, meteor_details


def test_identical_three_tokens():
    # Fmean 1, penalty 0.5 * (1/3)**3 = 1/54.
    assert meteor("a b c", "a b c") == pytest.approx(1 - 1 / 54)


def test_identical_single_token():
    # Penalty 0.5 * (1/1)**3 = 0.5.
    assert meteor("cat", "cat") == pytest.approx(0.5)


def test_no_overlap_and_empty_hypothesis():
    assert meteor("a b c", "x y z") == 0.0
    assert meteor("a b c", "") == 0.0


def test_empty_reference_raises():
    with pytest.raises(ValueError):
        meteor("", "a b")
    with pytest.raises(ValueError):
        meteor("   ", "a b")


def test_partial_recall():
    # P=1, R=1/2, F=0.5/0.95, penalty 0.5*(1/2)**3=0.0625.
    assert meteor("a b c d", "a b") == pytest.approx(0.5 / 0.95 * 0.9375)


def test_extra_hypothesis_tokens():
    # P=2/3, R=1, F=(2/3)/0.7, penalty 0.0625.
    assert meteor("a b", "a b c") == pytest.approx((2 / 3) / 0.7 * 0.9375)


def test_scrambled_order_penalised():
    # All matched but 2 chunks for 2 matches: penalty 0.5.
    assert meteor("a b", "b a") == pytest.approx(0.5)
    assert meteor("a b c", "c b a") < meteor("a b c", "a b c")


def test_repeated_tokens_matched_once_each():
    # matches=2, P=1, R=1/2, chunks=2 -> penalty 0.5.
    assert meteor("the cat the dog", "the the") == pytest.approx(
        0.5 / 0.95 * 0.5)
    assert meteor_details("a a", "a a a")["matches"] == 2


def test_details_components():
    d = meteor_details("a b c d", "a b")
    assert d["precision"] == 1.0
    assert d["recall"] == 0.5
    assert d["matches"] == 2
    assert d["chunks"] == 1
    assert d["reference_length"] == 4
    assert d["hypothesis_length"] == 2


def test_token_list_input_matches_string():
    assert meteor(["a", "b"], ["b", "a"]) == meteor("a b", "b a")


def test_corpus_meteor_mean():
    assert corpus_meteor(["a", "a b"], ["a", "x y"]) == pytest.approx(0.25)


def test_corpus_validation():
    with pytest.raises(ValueError):
        corpus_meteor([], [])
    with pytest.raises(ValueError):
        corpus_meteor(["a b"], ["a b", "c d"])


def test_parameter_validation():
    with pytest.raises(ValueError):
        meteor("a b", "a b", alpha=1.5)
    with pytest.raises(ValueError):
        meteor("a b", "a b", gamma=-0.1)
    with pytest.raises(ValueError):
        meteor("a b", "a b", beta=0)
    with pytest.raises(TypeError):
        meteor("a b", "a b", alpha="high")


def test_gamma_zero_removes_penalty():
    assert meteor("a b c", "a b c", gamma=0.0) == pytest.approx(1.0)


def test_alpha_extremes_weight_precision_or_recall():
    # alpha=0 -> Fmean = precision; alpha=1 -> Fmean = recall.
    assert meteor("a b c d", "a b", alpha=0.0, gamma=0.0) == pytest.approx(1.0)
    assert meteor("a b c d", "a b", alpha=1.0, gamma=0.0) == pytest.approx(0.5)
