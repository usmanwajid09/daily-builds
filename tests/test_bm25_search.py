"""Tests for bm25_search.model (BM25 ranking)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from bm25_search.model import BM25Index, CORPUS, tokenize


def test_tokenize_lowercases_and_strips_punctuation():
    assert tokenize("Python, PYTHON!") == ["python", "python"]


def test_tokenize_rejects_non_string():
    with pytest.raises(TypeError):
        tokenize(42)


def test_tokenize_rejects_empty():
    with pytest.raises(ValueError):
        tokenize("   !!!   ")


def test_python_query_ranks_python_docs_first():
    index = BM25Index(CORPUS)
    results = index.search("python programming language", top_n=3)
    assert results[0][0] == "python-intro"
    assert results[1][0] == "python-data"
    assert results[0][1] > results[1][1] > 0


def test_cats_query_returns_cats_doc():
    index = BM25Index(CORPUS)
    results = index.search("cats sleep", top_n=1)
    assert results[0][0] == "cats"


def test_unknown_terms_return_no_results():
    index = BM25Index(CORPUS)
    assert index.search("zxqv wjkl", top_n=3) == []


def test_top_n_limits_results():
    index = BM25Index(CORPUS)
    assert len(index.search("python", top_n=1)) == 1


def test_top_n_must_be_positive():
    index = BM25Index(CORPUS)
    with pytest.raises(ValueError):
        index.search("python", top_n=0)


def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        BM25Index([])


def test_empty_query_rejected():
    index = BM25Index(CORPUS)
    with pytest.raises(ValueError):
        index.search("")


def test_invalid_b_rejected():
    with pytest.raises(ValueError):
        BM25Index(CORPUS, b=1.5)
