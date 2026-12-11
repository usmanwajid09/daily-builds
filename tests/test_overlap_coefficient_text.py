"""Tests for overlap_coefficient_text.overlap_coefficient_text."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from overlap_coefficient_text.overlap_coefficient_text import (
    containment, is_contained, jaccard, overlap_coefficient, search, tokenize,
)


def test_tokenize():
    assert tokenize("Hello, World! 42") == ["hello", "world", "42"]
    assert tokenize("Hello World", lowercase=False) == ["Hello", "World"]
    assert tokenize("...") == []


def test_identical_is_one():
    assert overlap_coefficient("the quick fox", "the quick fox") == 1.0


def test_subset_is_one_unlike_jaccard():
    short = "machine learning"
    long = "an introduction to machine learning models and pipelines"
    assert overlap_coefficient(short, long) == 1.0
    assert jaccard(short, long) < 0.3


def test_known_value():
    # A={a,b,c}, B={b,c,d,e}: |inter|=2, min=3 -> 2/3
    assert overlap_coefficient("a b c", "b c d e") == pytest.approx(2 / 3)


def test_disjoint_is_zero():
    assert overlap_coefficient("cat dog", "fish bird") == 0.0


def test_symmetric():
    a, b = "one two three", "two three four five"
    assert overlap_coefficient(a, b) == overlap_coefficient(b, a)


def test_duplicates_ignored():
    assert overlap_coefficient("cat cat cat", "cat") == 1.0


def test_token_iterable_inputs():
    assert overlap_coefficient(["a", "b"], {"b", "c"}) == pytest.approx(0.5)
    assert overlap_coefficient(("x",), "x y z") == 1.0


def test_case_sensitivity_flag():
    assert overlap_coefficient("Cat", "cat") == 1.0
    assert overlap_coefficient("Cat", "cat", lowercase=False) == 0.0


def test_empty_edge_cases():
    assert overlap_coefficient("", "") == 1.0
    assert overlap_coefficient("", "words here") == 0.0
    assert overlap_coefficient("words here", "") == 0.0
    assert overlap_coefficient([], []) == 1.0


def test_containment_asymmetric():
    assert containment("machine learning", "machine learning models") == 1.0
    assert containment("machine learning models",
                       "machine learning") == pytest.approx(2 / 3)
    assert containment("", "anything") == 1.0
    assert containment("cat", "") == 0.0


def test_is_contained():
    assert is_contained("quick fox", "the quick brown fox")
    assert not is_contained("quick wolf", "the quick brown fox")


def test_jaccard_known_value():
    # {a,b,c} vs {b,c,d}: 2/4 = 0.5
    assert jaccard("a b c", "b c d") == pytest.approx(0.5)
    assert jaccard("", "") == 1.0


def test_search_ranking():
    docs = ["cooking recipes", "machine learning models intro",
            "learning to cook"]
    results = search("machine learning", docs, top_k=None)
    assert results[0][0] == 1 and results[0][2] == 1.0
    assert results[-1][2] == 0.0
    assert len(search("machine learning", docs, top_k=2)) == 2


def test_search_errors():
    with pytest.raises(ValueError):
        search("", ["some doc"])
    with pytest.raises(ValueError):
        search("query", [])
    with pytest.raises(TypeError):
        search("query", "a single document string")
    with pytest.raises(ValueError):
        search("query", ["doc"], top_k=0)


def test_type_errors():
    with pytest.raises(TypeError):
        tokenize(42)
    with pytest.raises(TypeError):
        overlap_coefficient("a b", 42)
    with pytest.raises(TypeError):
        overlap_coefficient(["a", 2], "a b")
