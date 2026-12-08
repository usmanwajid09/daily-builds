"""Tests for fuzzy_string_search.fuzzy_search."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from fuzzy_string_search.fuzzy_search import (
    CITIES, FuzzySearcher, fuzzy_search, levenshtein, similarity,
    trigram_similarity, trigrams,
)


def test_levenshtein_known_values():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("flaw", "lawn") == 2
    assert levenshtein("same", "same") == 0


def test_levenshtein_empty():
    assert levenshtein("", "abc") == 3
    assert levenshtein("abc", "") == 3
    assert levenshtein("", "") == 0


def test_levenshtein_case_sensitivity():
    assert levenshtein("Lahore", "lahore") == 0
    assert levenshtein("Lahore", "lahore", case_sensitive=True) == 1


def test_trigrams_padding():
    grams = trigrams("cat")
    assert "  c" in grams and "cat" in grams and "at " in grams


def test_trigram_similarity_identical_and_disjoint():
    assert trigram_similarity("lahore", "lahore") == pytest.approx(1.0)
    assert trigram_similarity("abc", "xyz") == 0.0


def test_similarity_identical_is_one():
    assert similarity("Karachi", "karachi") == pytest.approx(1.0)


def test_similarity_typo_beats_unrelated():
    assert similarity("Lahor", "Lahore") > similarity("Lahor", "Quetta")
    assert 0.0 <= similarity("abc", "xyz") < 0.5


def test_search_finds_typo_match_first():
    results = FuzzySearcher(CITIES).search("Lahor", top_k=3)
    assert results[0][0] == "Lahore"
    assert results[0][1] > 0.7


def test_search_threshold_filters():
    assert FuzzySearcher(CITIES).search("zzzzzz", threshold=0.9) == []
    assert FuzzySearcher(CITIES).search("Lahore", threshold=1.0)[0][0] == "Lahore"


def test_search_top_k_and_ordering():
    results = FuzzySearcher(["apple", "apply", "apples", "banana"]).search(
        "apple", threshold=0.0, top_k=2)
    assert len(results) == 2
    assert results[0] == ("apple", pytest.approx(1.0))
    assert results[0][1] >= results[1][1]


def test_fuzzy_search_convenience():
    assert fuzzy_search("Karachii", CITIES)[0][0] == "Karachi"


def test_searcher_validation():
    with pytest.raises(ValueError):
        FuzzySearcher([])
    with pytest.raises(TypeError):
        FuzzySearcher("Lahore")
    with pytest.raises(ValueError):
        FuzzySearcher(["Lahore", ""])
    with pytest.raises(ValueError):
        FuzzySearcher(["Lahore", 3])


def test_search_validation():
    searcher = FuzzySearcher(CITIES)
    with pytest.raises(ValueError):
        searcher.search("")
    with pytest.raises(ValueError):
        searcher.search("Lahore", threshold=1.5)
    with pytest.raises(ValueError):
        searcher.search("Lahore", threshold=-0.1)
    with pytest.raises(ValueError):
        searcher.search("Lahore", top_k=0)


def test_similarity_validation():
    with pytest.raises(ValueError):
        similarity("", "abc")
    with pytest.raises(TypeError):
        levenshtein("abc", 3)
    with pytest.raises(ValueError):
        trigrams("")
