"""Tests for keyword_extractor_rake.rake."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from keyword_extractor_rake.rake import (
    DEFAULT_STOPWORDS, RakeKeywordExtractor, candidate_phrases,
    extract_keywords, word_scores,
)

TEXT = ("Compatibility of systems of linear constraints over the set of natural "
        "numbers. Criteria of compatibility of a system of linear Diophantine "
        "equations are considered.")


def test_candidate_phrases_split_on_stopwords():
    assert candidate_phrases("cats and dogs") == [["cats"], ["dogs"]]


def test_candidate_phrases_split_on_punctuation():
    phrases = candidate_phrases("linear systems. linear equations; matrix rank")
    assert phrases == [["linear", "systems"], ["linear", "equations"], ["matrix", "rank"]]


def test_candidate_phrases_lowercase():
    assert candidate_phrases("Machine Learning") == [["machine", "learning"]]


def test_custom_stopwords():
    assert candidate_phrases("cats versus dogs", stopwords={"versus"}) == [["cats"], ["dogs"]]


def test_min_and_max_phrase_words():
    text = "solo. two words. three word phrase here"
    assert candidate_phrases(text, min_phrase_words=2, max_phrase_words=2) == [["two", "words"]]


def test_word_scores_formula():
    scores = word_scores([["linear", "systems"], ["linear", "equations"]])
    # linear: freq 2, degree 2 -> 2.0 ; systems: freq 1, degree 1 -> 2.0
    assert scores["linear"] == pytest.approx(2.0)
    assert scores["systems"] == pytest.approx(2.0)


def test_word_scores_single_word_phrase():
    assert word_scores([["cats"]])["cats"] == pytest.approx(1.0)


def test_extract_ranks_multiword_phrases_high():
    results = extract_keywords(TEXT, top_k=3)
    assert len(results) == 3
    assert results[0][1] >= results[1][1] >= results[2][1]
    assert "linear" in " ".join(p for p, _ in results)


def test_extract_top_k_limits_and_dedupes():
    results = extract_keywords("linear systems. linear systems. linear systems.", top_k=10)
    assert [p for p, _ in results] == ["linear systems"]


def test_extract_only_stopwords_returns_empty():
    assert extract_keywords("the and of to") == []


def test_default_stopwords_contains_the():
    assert "the" in DEFAULT_STOPWORDS


def test_extractor_min_phrase_words():
    results = RakeKeywordExtractor(min_phrase_words=2).extract("cats. machine learning models")
    assert all(len(p.split()) >= 2 for p, _ in results)


@pytest.mark.parametrize("bad", ["", "   "])
def test_empty_text_rejected(bad):
    with pytest.raises(ValueError):
        extract_keywords(bad)


def test_non_string_text_rejected():
    with pytest.raises(TypeError):
        extract_keywords(42)


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": -1}, {"top_k": 1.5}])
def test_bad_top_k_rejected(kwargs):
    with pytest.raises(ValueError):
        extract_keywords("machine learning", **kwargs)


def test_bad_phrase_bounds_rejected():
    with pytest.raises(ValueError):
        RakeKeywordExtractor(min_phrase_words=3, max_phrase_words=2)
    with pytest.raises(ValueError):
        candidate_phrases("text here", min_phrase_words=0)


def test_word_scores_validation():
    with pytest.raises(ValueError):
        word_scores([])
    with pytest.raises(TypeError):
        word_scores("cats dogs")
