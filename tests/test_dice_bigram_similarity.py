"""Tests for dice_bigram_similarity.dice_bigram_similarity."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from dice_bigram_similarity.dice_bigram_similarity import (
    bigrams, dice_distance, dice_similarity, most_similar,
)


def test_bigrams_basic():
    assert bigrams("night") == {"ni", "ig", "gh", "ht"}


def test_bigrams_short_and_empty():
    assert bigrams("") == set()
    assert bigrams("a") == set()
    assert bigrams("ab") == {"ab"}


def test_bigrams_lowercase_flag():
    assert bigrams("Ab") == {"ab"}
    assert bigrams("Ab", lowercase=False) == {"Ab"}


def test_identical_is_one():
    assert dice_similarity("machine learning", "machine learning") == 1.0


def test_known_value_night_nacht():
    # Only "ht" is shared: 2*1 / (4+4) = 0.25
    assert dice_similarity("night", "nacht") == pytest.approx(0.25)


def test_known_value_partial():
    # "abcd" -> {ab,bc,cd}; "abce" -> {ab,bc,ce}; 2*2/6 = 2/3
    assert dice_similarity("abcd", "abce") == pytest.approx(2 / 3)


def test_no_shared_bigrams_is_zero():
    assert dice_similarity("abc", "xyz") == 0.0


def test_symmetric_and_bounded():
    score = dice_similarity("kitten", "sitting")
    assert score == dice_similarity("sitting", "kitten")
    assert 0.0 <= score <= 1.0


def test_case_insensitive_by_default():
    assert dice_similarity("Python", "python") == 1.0
    assert dice_similarity("Python", "python", lowercase=False) < 1.0


def test_short_string_edge_cases():
    assert dice_similarity("", "") == 1.0
    assert dice_similarity("a", "a") == 1.0
    assert dice_similarity("a", "b") == 0.0
    assert dice_similarity("", "abc") == 0.0
    assert dice_similarity("a", "abc") == 0.0


def test_distance_complements_similarity():
    assert dice_distance("night", "nacht") == pytest.approx(0.75)
    assert dice_distance("same", "same") == 0.0


def test_most_similar_ranking():
    ranked = most_similar("michal", ["rachel", "michael", "miguel"])
    assert ranked[0][0] == "michael"
    assert ranked[0][1] == pytest.approx(8 / 11)
    assert [s for _, s in ranked] == sorted((s for _, s in ranked), reverse=True)


def test_most_similar_top_k_and_none():
    cands = ["cat", "cats", "dog", "catalog"]
    assert len(most_similar("cat", cands, top_k=2)) == 2
    assert len(most_similar("cat", cands, top_k=None)) == 4
    assert most_similar("cat", cands, top_k=99)[0] == ("cat", 1.0)


def test_most_similar_ties_keep_order():
    ranked = most_similar("ab", ["xy", "zw"], top_k=None)
    assert ranked == [("xy", 0.0), ("zw", 0.0)]


def test_type_errors():
    with pytest.raises(TypeError):
        dice_similarity("abc", 123)
    with pytest.raises(TypeError):
        bigrams(None)
    with pytest.raises(TypeError):
        most_similar("abc", "not-a-list-of-candidates")
    with pytest.raises(TypeError):
        most_similar("abc", ["ok", 5])


def test_value_errors():
    with pytest.raises(ValueError):
        most_similar("abc", [])
    with pytest.raises(ValueError):
        most_similar("abc", ["abc"], top_k=0)
    with pytest.raises(TypeError):
        most_similar("abc", ["abc"], top_k=1.5)
