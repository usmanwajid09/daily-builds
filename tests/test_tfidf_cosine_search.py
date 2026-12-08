"""Tests for tfidf_cosine_search.tfidf_search."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from tfidf_cosine_search.tfidf_search import CORPUS, TfidfIndex, tokenize


def test_tokenize():
    assert tokenize("Python, PYTHON! 3.12") == ["python", "python", "3", "12"]


def test_tokenize_validation():
    with pytest.raises(TypeError):
        tokenize(5)
    with pytest.raises(ValueError):
        tokenize("!!! ???")


def test_search_ranks_relevant_doc_first():
    results = TfidfIndex(CORPUS).search("python programming language", top_k=3)
    assert results[0][0] == "python-intro"
    assert results[0][1] > results[1][1] > 0


def test_search_cats():
    assert TfidfIndex(CORPUS).search("cats sleep", top_k=1)[0][0] == "cats"


def test_out_of_vocabulary_query_returns_empty():
    assert TfidfIndex(CORPUS).search("xylophone zebra") == []


def test_add_document_then_search():
    index = TfidfIndex(CORPUS)
    index.add_document("ml", "machine learning from data")
    assert index.num_docs == len(CORPUS) + 1
    assert index.search("machine learning", top_k=1)[0][0] == "ml"


def test_add_documents_mapping():
    index = TfidfIndex()
    index.add_documents({"a": "red apple", "b": "green pear"})
    assert index.document_ids == ["a", "b"]


def test_vocabulary_sorted_and_complete():
    index = TfidfIndex({"a": "banana apple", "b": "apple cherry"})
    assert index.vocabulary == ["apple", "banana", "cherry"]


def test_idf_rare_term_higher_than_common():
    index = TfidfIndex(CORPUS)
    assert index.idf("satellites") > index.idf("python") > 0


def test_idf_formula():
    index = TfidfIndex({"a": "apple banana", "b": "apple cherry", "c": "date"})
    assert index.idf("apple") == pytest.approx(math.log(4 / 3) + 1)
    assert index.document_frequency("apple") == 2
    assert index.document_frequency("missing") == 0


def test_cosine_similarity_bounds():
    assert TfidfIndex.cosine_similarity({"a": 1.0}, {"a": 2.0}) == pytest.approx(1.0)
    assert TfidfIndex.cosine_similarity({"a": 1.0}, {"b": 1.0}) == 0.0
    assert TfidfIndex.cosine_similarity({}, {"b": 1.0}) == 0.0


def test_document_vector_weights():
    index = TfidfIndex({"a": "apple apple banana", "b": "banana cherry"})
    vec = index.document_vector("a")
    assert vec["apple"] > vec["banana"] > 0
    with pytest.raises(KeyError):
        index.document_vector("nope")


def test_top_k_limits_results():
    index = TfidfIndex({f"d{i}": "shared term here" for i in range(6)})
    assert len(index.search("shared", top_k=2)) == 2


def test_duplicate_and_empty_doc_rejected():
    index = TfidfIndex({"a": "apple"})
    with pytest.raises(ValueError):
        index.add_document("a", "banana")
    with pytest.raises(ValueError):
        index.add_document("", "banana")
    with pytest.raises(ValueError):
        index.add_document("b", "!!!")


def test_search_validation():
    with pytest.raises(ValueError):
        TfidfIndex().search("apple")
    with pytest.raises(ValueError):
        TfidfIndex(CORPUS).search("python", top_k=0)
    with pytest.raises(ValueError):
        TfidfIndex(CORPUS).search("   ")


def test_constructor_rejects_non_mapping():
    with pytest.raises(TypeError):
        TfidfIndex(["apple banana"])
