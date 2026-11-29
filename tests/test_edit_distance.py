"""Tests for edit_distance."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from edit_distance import (
    levenshtein,
    damerau_levenshtein,
    normalized_similarity,
    best_match,
    distance_matrix,
)


def test_levenshtein_classic_examples():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("flaw", "lawn") == 2
    assert levenshtein("gumbo", "gambol") == 2


def test_levenshtein_identical_is_zero():
    assert levenshtein("apple", "apple") == 0
    assert levenshtein("", "") == 0


def test_levenshtein_empty_string():
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "") == 3


def test_levenshtein_single_operations():
    assert levenshtein("cat", "cut") == 1  # substitution
    assert levenshtein("cat", "cats") == 1  # insertion
    assert levenshtein("cats", "cat") == 1  # deletion


def test_levenshtein_is_symmetric():
    assert levenshtein("abc", "xyz") == levenshtein("xyz", "abc")
    assert levenshtein("kitten", "sitting") == levenshtein("sitting", "kitten")


def test_damerau_transposition_costs_one():
    assert damerau_levenshtein("ab", "ba") == 1
    assert damerau_levenshtein("ca", "ac") == 1
    assert levenshtein("ab", "ba") == 2  # plain Levenshtein needs two subs


def test_damerau_transposition_plus_insertion():
    assert damerau_levenshtein("ca", "abc") == 2
    assert levenshtein("ca", "abc") == 3


def test_damerau_classic_examples():
    assert damerau_levenshtein("kitten", "sitting") == 3
    assert damerau_levenshtein("flaw", "lawn") == 2


def test_damerau_empty_and_identical():
    assert damerau_levenshtein("", "") == 0
    assert damerau_levenshtein("", "abc") == 3
    assert damerau_levenshtein("same", "same") == 0


def test_normalized_similarity_bounds():
    assert normalized_similarity("apple", "apple") == 1.0
    assert normalized_similarity("", "") == 1.0
    assert normalized_similarity("abc", "xyz") == 0.0
    sim = normalized_similarity("kitten", "sitting")
    assert 0.0 < sim < 1.0
    assert abs(sim - (1.0 - 3 / 7)) < 1e-9


def test_normalized_similarity_damerau_metric():
    # "ab" vs "ba": Damerau distance 1 -> sim 0.5; Levenshtein 2 -> sim 0.0
    assert normalized_similarity("ab", "ba", metric="damerau") == 0.5
    assert normalized_similarity("ab", "ba", metric="levenshtein") == 0.0


def test_normalized_similarity_bad_metric():
    with pytest.raises(ValueError):
        normalized_similarity("a", "b", metric="jaro")


def test_best_match_top_result():
    words = ["apple", "apply", "apples", "banana", "grape", "pineapple"]
    result = best_match("aple", words, limit=1)
    assert result == [("apple", 1, 0.8)]


def test_best_match_order_and_limit():
    words = ["apple", "apply", "apples", "banana", "grape"]
    result = best_match("aple", words, limit=3)
    assert len(result) == 3
    assert result[0][0] == "apple"
    assert [d for _, d, _ in result] == sorted(d for _, d, _ in result)


def test_best_match_tie_breaks_alphabetically():
    result = best_match("cat", ["bat", "cut", "dog"], limit=3)
    assert result[0][0] == "bat"  # bat and cut both distance 1; bat first
    assert result[1][0] == "cut"


def test_best_match_damerau_metric():
    result = best_match("ba", ["ab", "bb", "ca"], metric="damerau", limit=1)
    assert result[0][0] == "ab"
    assert result[0][1] == 1


def test_best_match_empty_candidates():
    with pytest.raises(ValueError):
        best_match("apple", [])


def test_best_match_bad_limit():
    with pytest.raises(ValueError):
        best_match("apple", ["apple"], limit=0)
    with pytest.raises(ValueError):
        best_match("apple", ["apple"], limit=-2)


def test_distance_matrix():
    matrix = distance_matrix(["cat", "cut", "dog"])
    assert matrix == [[0, 1, 3], [1, 0, 3], [3, 3, 0]]
    assert matrix[0][1] == matrix[1][0]  # symmetric


def test_non_string_inputs_raise():
    with pytest.raises(TypeError):
        levenshtein("a", 5)
    with pytest.raises(TypeError):
        damerau_levenshtein(None, "b")
    with pytest.raises(TypeError):
        normalized_similarity("a", 3)
    with pytest.raises(TypeError):
        best_match("a", "not-a-list")
    with pytest.raises(TypeError):
        best_match("a", [1, 2])
