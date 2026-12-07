"""Tests for collocation_finder."""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from collocation_finder import find_collocations, tokenize

TEXT = ("machine learning models learn. machine learning is fun. "
        "deep learning uses machine learning data.")


def test_tokenize():
    assert tokenize("Hello, World! It's 2026.") == ["hello", "world", "it's"]


def test_finds_repeated_bigram():
    results = find_collocations(TEXT, min_count=2)
    assert results[0].bigram == ("machine", "learning")
    assert results[0].count == 3


def test_pmi_value():
    # tokens after stopword removal: machine learning models learn machine
    # learning fun deep learning uses machine learning data  (n=13)
    top = find_collocations(TEXT, min_count=2)[0]
    assert top.pmi == pytest.approx(math.log2(3 * 13 / (3 * 4)))


def test_scores_positive_for_real_collocation():
    top = find_collocations(TEXT, min_count=2, measure="log_likelihood")[0]
    assert top.chi_square > 0 and top.log_likelihood > 0


def test_ranking_by_each_measure():
    for measure in ("pmi", "chi_square", "log_likelihood"):
        results = find_collocations(TEXT, min_count=2, measure=measure)
        values = [getattr(c, measure) for c in results]
        assert values == sorted(values, reverse=True)


def test_min_count_and_top_n():
    assert find_collocations(TEXT, min_count=99) == []
    assert len(find_collocations(TEXT, min_count=1, top_n=2)) == 2


def test_stopword_filtering_toggle():
    text = "the cat and the cat and the dog"
    filtered = find_collocations(text, min_count=1)
    assert all("the" not in c.bigram for c in filtered)
    unfiltered = find_collocations(text, min_count=1, remove_stopwords=False)
    assert any("the" in c.bigram for c in unfiltered)


def test_token_list_input():
    results = find_collocations(["new", "york", "new", "york", "city"], min_count=2)
    assert results[0].bigram == ("new", "york") and results[0].count == 2


def test_validation_errors():
    with pytest.raises(ValueError):
        find_collocations("only")
    with pytest.raises(ValueError):
        find_collocations("the and of")  # all stopwords
    with pytest.raises(ValueError, match="measure"):
        find_collocations(TEXT, measure="dice")
    with pytest.raises(ValueError):
        find_collocations(TEXT, min_count=0)
    with pytest.raises(ValueError):
        find_collocations(TEXT, top_n=0)
    with pytest.raises(TypeError):
        find_collocations(42)
    with pytest.raises(TypeError):
        find_collocations(["ok", 3])
    with pytest.raises(TypeError):
        tokenize(None)


def test_strong_association_beats_chance_pair():
    text = "new york " * 5 + "the city is big and the city is old"
    results = find_collocations(text, min_count=2, measure="log_likelihood")
    assert results[0].bigram == ("new", "york")


def test_bigram_counts_and_fields():
    top = find_collocations("a b a b a b", min_count=1, remove_stopwords=False)[0]
    assert top.count >= 2
    assert isinstance(top.pmi, float)


def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        find_collocations("")
    with pytest.raises(ValueError):
        find_collocations([])
