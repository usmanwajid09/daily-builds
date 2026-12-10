"""Tests for aho_corasick_search.aho_corasick."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from aho_corasick_search.aho_corasick import AhoCorasick


def test_classic_ushers():
    searcher = AhoCorasick(["he", "she", "hers", "his"])
    assert searcher.find_all("ushers") == [
        ("she", 1, 4), ("he", 2, 4), ("hers", 2, 6)]


def test_suffix_patterns_all_reported():
    searcher = AhoCorasick(["abcd", "bcd", "cd", "d"])
    assert searcher.find_all("abcd") == [
        ("abcd", 0, 4), ("bcd", 1, 4), ("cd", 2, 4), ("d", 3, 4)]


def test_overlapping_matches_counted():
    searcher = AhoCorasick(["a", "aa", "aaa"])
    assert searcher.count("aaaa") == {"a": 4, "aa": 3, "aaa": 2}
    assert len(searcher.find_all("aaaa")) == 9


def test_overlapping_same_pattern():
    searcher = AhoCorasick(["ana"])
    assert searcher.find_all("banana") == [("ana", 1, 4), ("ana", 3, 6)]


def test_multiple_occurrences_positions():
    searcher = AhoCorasick(["ab"])
    assert searcher.find_all("ab ab ab") == [
        ("ab", 0, 2), ("ab", 3, 5), ("ab", 6, 8)]


def test_no_match_and_empty_text():
    searcher = AhoCorasick(["python", "data"])
    assert searcher.find_all("nothing here") == []
    assert searcher.find_all("") == []


def test_count_includes_zeros():
    searcher = AhoCorasick(["cat", "dog"])
    assert searcher.count("cat cat") == {"cat": 2, "dog": 0}


def test_duplicates_deduplicated():
    searcher = AhoCorasick(["he", "he", "she"])
    assert searcher.patterns == ["he", "she"]
    assert len(searcher) == 2
    assert searcher.count("he") == {"he": 1, "she": 0}


def test_case_sensitive():
    assert AhoCorasick(["Python"]).find_all("python") == []
    assert AhoCorasick(["Python"]).find_all("Python") == [("Python", 0, 6)]


def test_pattern_longer_than_text():
    assert AhoCorasick(["abcdefgh"]).find_all("abc") == []


def test_phrase_and_suffix_pattern():
    searcher = AhoCorasick(["machine learning", "learning"])
    assert searcher.find_all("machine learning") == [
        ("machine learning", 0, 16), ("learning", 8, 16)]


def test_contains_and_len():
    searcher = AhoCorasick(["cat", "dog"])
    assert "cat" in searcher
    assert "bird" not in searcher
    assert len(searcher) == 2


def test_empty_patterns_raise():
    with pytest.raises(ValueError):
        AhoCorasick([])
    with pytest.raises(ValueError):
        AhoCorasick(["cat", ""])


def test_single_string_patterns_raise():
    with pytest.raises(TypeError):
        AhoCorasick("cat")
    with pytest.raises(TypeError):
        AhoCorasick(["cat", 3])


def test_non_string_text_raises():
    with pytest.raises(TypeError):
        AhoCorasick(["cat"]).find_all(123)
