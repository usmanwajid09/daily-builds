"""Tests for keyword_in_context (KWIC concordance)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from keyword_in_context import Concordance, find_keyword, format_line

CORPUS = [
    "To be, or not to be",
    "that is the question",
    "The cat sat on the mat",
    "the dog chased the cat",
]


def test_finds_all_occurrences_case_insensitive():
    hits = find_keyword("the", CORPUS)
    # line 2: 1, line 3: "The" + "the" = 2, line 4: 2
    assert len(hits) == 5
    assert [h.line_no for h in hits] == [2, 3, 3, 4, 4]


def test_case_insensitive_by_default():
    hits = find_keyword("TO", CORPUS)
    assert len(hits) == 2
    assert hits[0].keyword == "To"


def test_case_sensitive():
    hits = find_keyword("The", CORPUS, case_sensitive=True)
    assert len(hits) == 1
    assert hits[0].line_no == 3


def test_window_limits_context():
    hits = find_keyword("cat", CORPUS, window=1)
    assert hits[0].left == ["The"]
    assert hits[0].right == ["sat"]
    assert hits[1].left == ["the"]
    assert hits[1].right == []


def test_window_zero_gives_no_context():
    hits = find_keyword("cat", CORPUS, window=0)
    assert hits[0].left == [] and hits[0].right == []


def test_position_and_line_numbers():
    hits = find_keyword("to", CORPUS)
    assert hits[0].line_no == 1 and hits[0].position == 0
    assert hits[1].line_no == 1 and hits[1].position == 4


def test_no_match_returns_empty_list():
    assert find_keyword("zebra", CORPUS) == []


def test_regex_mode():
    hits = find_keyword(r"c\w+t", CORPUS, regex=True)
    assert [h.keyword for h in hits] == ["cat", "cat"]


def test_invalid_regex_raises():
    with pytest.raises(ValueError, match="invalid regular expression"):
        find_keyword(r"[unclosed", CORPUS, regex=True)


def test_empty_keyword_raises():
    with pytest.raises(ValueError, match="non-empty string"):
        find_keyword("", CORPUS)


def test_negative_window_raises():
    with pytest.raises(ValueError, match="window must be >= 0"):
        find_keyword("cat", CORPUS, window=-1)


def test_empty_corpus_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        find_keyword("cat", "")


def test_string_corpus_split_into_lines():
    hits = find_keyword("cat", "The cat sat\nthe dog chased the cat")
    assert len(hits) == 2
    assert hits[1].line_no == 2


def test_format_line_aligns_keywords():
    conc = Concordance(CORPUS)
    lines = conc.concordance("cat", window=2)
    assert len(lines) == 2
    assert "[cat]" in lines[0] and "[cat]" in lines[1]
    # Aligned: the '[' starts at the same column in both lines.
    assert lines[0].index("[") == lines[1].index("[")


def test_concordance_class_search_matches_function():
    conc = Concordance(CORPUS)
    assert len(conc.search("dog")) == 1
    assert len(conc) == 4


def test_str_renders_bracketed_keyword():
    hit = find_keyword("sat", CORPUS, window=1)[0]
    assert str(hit) == "cat [sat] on"
