"""Tests for jaccard_similarity_search.jaccard_search."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from jaccard_similarity_search.jaccard_search import (
    CORPUS, JaccardIndex, jaccard, shingles, tokenize)


def test_tokenize():
    assert tokenize("Python, PYTHON! 3") == ["python", "python", "3"]


def test_jaccard_values():
    assert jaccard({1, 2, 3}, {2, 3, 4}) == pytest.approx(0.5)
    assert jaccard({1, 2}, {1, 2}) == 1.0
    assert jaccard({1}, {2}) == 0.0


def test_jaccard_empty_sets():
    assert jaccard(set(), set()) == 1.0
    assert jaccard({1}, set()) == 0.0


def test_shingles_unigrams_and_bigrams():
    assert shingles("a b a") == {("a",), ("b",)}
    assert shingles("a b c", n=2) == {("a", "b"), ("b", "c")}


def test_shingles_short_text_single_shingle():
    assert shingles("hello", n=3) == {("hello",)}


def test_shingles_validation():
    with pytest.raises(ValueError):
        shingles("a b", n=0)
    with pytest.raises(TypeError):
        shingles("a b", n="2")
    with pytest.raises(ValueError):
        shingles("!!!")


def test_search_ranks_python_docs_first():
    results = JaccardIndex(CORPUS).search(
        "python programming and data analysis", top_k=2)
    assert [d for d, _ in results] == ["python-data", "python-intro"]
    assert results[0][1] > results[1][1] > 0


def test_search_exact_match_scores_one():
    index = JaccardIndex([("x", "alpha beta gamma"), ("y", "delta epsilon")])
    assert index.search("gamma beta alpha") == [("x", 1.0)]


def test_search_no_overlap_returns_empty():
    assert JaccardIndex(CORPUS).search("zxqv wjkl") == []


def test_search_threshold_and_top_k():
    index = JaccardIndex(CORPUS)
    assert len(index.search("python", top_k=1)) == 1
    assert index.search("python", threshold=0.99) == []
    assert all(s >= 0.1 for _, s in index.search("python data", threshold=0.1))


def test_bigram_index():
    index = JaccardIndex(CORPUS, shingle_size=2)
    results = index.search("data science")
    assert results and results[0][0] == "python-intro"


def test_similar_to_excludes_self():
    index = JaccardIndex(CORPUS)
    results = index.similar_to("cats", top_k=3)
    assert results[0][0] == "dogs"
    assert "cats" not in [d for d, _ in results]
    with pytest.raises(ValueError):
        index.similar_to("nope")


def test_index_validation():
    with pytest.raises(ValueError):
        JaccardIndex([])
    with pytest.raises(ValueError):
        JaccardIndex([("a", "one two"), ("a", "three four")])
    with pytest.raises(ValueError):
        JaccardIndex([("", "one two")])


def test_search_validation():
    index = JaccardIndex(CORPUS)
    with pytest.raises(ValueError):
        index.search("python", top_k=0)
    with pytest.raises(ValueError):
        index.search("python", threshold=1.5)
    with pytest.raises(ValueError):
        index.search("   ")
