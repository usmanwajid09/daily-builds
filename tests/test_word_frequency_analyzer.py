"""Tests for word_frequency_analyzer.model."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from word_frequency_analyzer.model import (
    SAMPLE_TEXT,
    WordFrequencyAnalyzer,
    tokenize,
)

SMALL = "the cat sat on the mat"


def test_tokenize_lowercases_and_keeps_words():
    assert tokenize("Python, PYTHON!") == ["python", "python"]


def test_tokenize_removes_stopwords():
    assert tokenize("the cat sat on the mat", remove_stopwords=True) == [
        "cat", "sat", "mat",
    ]


def test_tokenize_rejects_non_string():
    with pytest.raises(TypeError):
        tokenize(42)


def test_tokenize_rejects_empty():
    with pytest.raises(ValueError):
        tokenize("   !!!   ")


def test_tokenize_rejects_all_stopwords():
    with pytest.raises(ValueError):
        tokenize("the and of", remove_stopwords=True)


def test_counts_and_ranks_on_small_text():
    analyzer = WordFrequencyAnalyzer(SMALL, remove_stopwords=False)
    assert analyzer.total_tokens == 6
    assert analyzer.unique_tokens == 5
    assert analyzer.most_common(1) == [("the", 2)]
    assert analyzer.frequency("cat") == 1
    assert analyzer.frequency("dog") == 0
    assert analyzer.rank_of("cat") == 2
    assert analyzer.rank_of("dog") is None


def test_hapax_legomena():
    analyzer = WordFrequencyAnalyzer(SMALL, remove_stopwords=False)
    assert analyzer.hapax_legomena() == ["cat", "mat", "on", "sat"]
    assert analyzer.hapax_count() == 4


def test_most_common_n_must_be_positive():
    analyzer = WordFrequencyAnalyzer(SMALL)
    with pytest.raises(ValueError):
        analyzer.most_common(0)


def test_sample_text_top_word_is_python():
    analyzer = WordFrequencyAnalyzer(SAMPLE_TEXT)
    assert analyzer.most_common(1) == [("python", 9)]
    assert analyzer.rank_of("python") == 1
    assert analyzer.rank_of("data") == 2


def test_zipf_fit_slope_negative_and_correlated():
    analyzer = WordFrequencyAnalyzer(SAMPLE_TEXT)
    fit = analyzer.zipf_fit()
    assert -1.5 < fit["slope"] < -0.3
    assert fit["correlation"] < -0.9
    assert 0 < fit["r_squared"] <= 1


def test_zipf_fit_needs_three_distinct_words():
    analyzer = WordFrequencyAnalyzer("cat cat dog")
    with pytest.raises(ValueError):
        analyzer.zipf_fit()


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        WordFrequencyAnalyzer("")
