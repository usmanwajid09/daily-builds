"""Tests for spice_score.spice_score."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from spice_score.spice_score import (
    corpus_spice,
    parse_tuples,
    spice_breakdown,
    spice_score,
    tokenize,
)


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("A Red Cat!") == ["a", "red", "cat"]


def test_parse_objects_attribute_and_relation():
    assert parse_tuples("a red cat on a mat") == {
        ("object", "cat"),
        ("object", "mat"),
        ("attribute", "cat", "red"),
        ("relation", "cat", "on", "mat"),
    }


def test_parse_adjective_chain_attaches_both():
    tuples = parse_tuples("a small red cat")
    assert ("attribute", "cat", "small") in tuples
    assert ("attribute", "cat", "red") in tuples


def test_parse_copula_attribute():
    assert ("attribute", "cat", "red") in parse_tuples("the cat is red")


def test_parse_relation_skips_verb():
    tuples = parse_tuples("a cat sits on a mat")
    assert ("relation", "cat", "on", "mat") in tuples


def test_unknown_noun_still_counts_as_object():
    assert ("object", "giraffe") in parse_tuples("a giraffe")


def test_identical_caption_scores_one():
    assert spice_score("a red cat on a mat",
                       ["a red cat on a mat"]) == pytest.approx(1.0)


def test_no_overlap_scores_zero():
    assert spice_score("a dog", ["a cat"]) == pytest.approx(0.0)


def test_partial_match_hand_computed():
    # Candidate has 3 tuples, reference 4, all 3 candidate tuples match:
    # P = 1, R = 3/4, F1 = 2*(3/4)/(1+3/4) = 6/7.
    score = spice_score("a cat on a mat", ["a red cat on a mat"])
    assert score == pytest.approx(6 / 7)


def test_breakdown_precision_recall():
    result = spice_breakdown("a cat on a mat", ["a red cat on a mat"])
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(0.75)
    assert len(result["matched"]) == 3


def test_reference_union_used():
    # "rug" tuple comes only from the second reference.
    refs = ["a cat on a mat", "a cat on a rug"]
    assert spice_score("a cat on a rug", refs) > 0.5


def test_corpus_spice_is_mean():
    candidates = ["a cat", "a dog"]
    refs = [["a cat"], ["a cat"]]
    assert corpus_spice(candidates, refs) == pytest.approx(0.5)


def test_empty_candidate_raises():
    with pytest.raises(ValueError):
        spice_score("", ["a cat"])
    with pytest.raises(ValueError):
        spice_score("   ", ["a cat"])


def test_empty_references_raise():
    with pytest.raises(ValueError):
        spice_score("a cat", [])
    with pytest.raises(ValueError):
        spice_score("a cat", "a cat")  # a bare string is not a list


def test_caption_without_objects_raises():
    with pytest.raises(ValueError):
        parse_tuples("the and of")


def test_corpus_length_mismatch_raises():
    with pytest.raises(ValueError):
        corpus_spice(["a cat", "a dog"], [["a cat"]])
