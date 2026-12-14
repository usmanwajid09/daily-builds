"""Tests for pointwise_mutual_info_text.pointwise_mutual_info_text."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from pointwise_mutual_info_text.pointwise_mutual_info_text import (
    count_bigrams,
    count_unigrams,
    find_collocations,
    normalized_pmi,
    pmi,
    tokenize,
)

TEXT = ("machine learning models learn from data and deep learning "
        "models learn representations machine learning uses data")


def test_tokenize_lowercases():
    assert tokenize("Machine Learning!") == ["machine", "learning"]


def test_count_unigrams_and_bigrams():
    assert count_unigrams("a b a") == {"a": 2, "b": 1}
    assert count_bigrams("a b a b") == {("a", "b"): 2, ("b", "a"): 1}


def test_pmi_known_value():
    # P(x,y)=1/2, P(x)=P(y)=1/2 -> log2(0.5/0.25) = 1 bit.
    assert pmi(2, 2, 2, 4) == pytest.approx(1.0)


def test_pmi_independence_is_zero():
    # P(x,y)=1/4 = P(x)P(y) with P(x)=P(y)=1/2.
    assert pmi(1, 2, 2, 4) == pytest.approx(0.0)


def test_pmi_negative_when_repelling():
    assert pmi(1, 10, 10, 20) < 0


def test_normalized_pmi_known_values():
    # Exclusive pair: NPMI = 1. Independent pair: NPMI = 0.
    assert normalized_pmi(2, 2, 2, 4) == pytest.approx(1.0)
    assert normalized_pmi(1, 2, 2, 4) == pytest.approx(0.0)


def test_normalized_pmi_within_bounds():
    for row in find_collocations(TEXT, min_count=1, top_n=50):
        assert -1.0 - 1e-9 <= row["npmi"] <= 1.0 + 1e-9


def test_find_collocations_finds_machine_learning():
    results = find_collocations(TEXT, min_count=2)
    bigrams = [r["bigram"] for r in results]
    assert ("machine", "learning") in bigrams
    row = results[bigrams.index(("machine", "learning"))]
    assert row["count"] == 2
    # 16 tokens total; machine x2, learning x3, bigram x2.
    expected = math.log2((2 / 16) / ((2 / 16) * (3 / 16)))
    assert row["pmi"] == pytest.approx(expected)


def test_min_count_filter():
    results = find_collocations(TEXT, min_count=3)
    assert all(r["count"] >= 3 for r in results)
    assert ("machine", "learning") not in [r["bigram"] for r in results]


def test_sort_by_count_and_top_n():
    results = find_collocations(TEXT, min_count=1, top_n=3,
                                sort_by="count")
    assert len(results) == 3
    counts = [r["count"] for r in results]
    assert counts == sorted(counts, reverse=True)


def test_exclude_stopwords():
    results = find_collocations("the cat and the dog and the cat",
                                min_count=1, exclude_stopwords=True)
    for row in results:
        assert "the" not in row["bigram"]
        assert "and" not in row["bigram"]


def test_results_sorted_by_pmi_descending():
    results = find_collocations(TEXT, min_count=1, top_n=50)
    scores = [r["pmi"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_empty_or_single_token_raises():
    with pytest.raises(ValueError):
        find_collocations("")
    with pytest.raises(ValueError):
        find_collocations("lonely")
    with pytest.raises(ValueError):
        count_bigrams("lonely")


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        find_collocations(TEXT, min_count=0)
    with pytest.raises(ValueError):
        find_collocations(TEXT, top_n=0)
    with pytest.raises(ValueError):
        find_collocations(TEXT, sort_by="frequency")


def test_invalid_counts_raise():
    with pytest.raises(ValueError):
        pmi(0, 2, 2, 4)
    with pytest.raises(ValueError):
        pmi(3, 2, 2, 4)  # joint count exceeds unigram count
    with pytest.raises(ValueError):
        normalized_pmi(1, 5, 2, 4)  # unigram count exceeds total
