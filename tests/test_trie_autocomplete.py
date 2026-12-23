"""Tests for trie_autocomplete."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from trie_autocomplete.trie_autocomplete import Trie


@pytest.fixture()
def trie():
    t = Trie()
    for word, freq in [("apple", 50), ("app", 30), ("application", 20),
                       ("apply", 35), ("banana", 40), ("band", 10)]:
        t.insert(word, freq)
    return t


def test_search_found_and_missing(trie):
    assert trie.search("apple") is True
    assert trie.search("appl") is False
    assert trie.search("zebra") is False


def test_contains(trie):
    assert "banana" in trie
    assert "ban" not in trie
    assert 42 not in trie


def test_starts_with(trie):
    assert trie.starts_with("app") is True
    assert trie.starts_with("apples") is False
    assert trie.starts_with("") is True
    assert Trie().starts_with("") is False


def test_autocomplete_ranked_by_frequency(trie):
    assert trie.autocomplete("app") == ["apple", "apply", "app", "application"]


def test_autocomplete_limit(trie):
    assert trie.autocomplete("app", limit=2) == ["apple", "apply"]


def test_autocomplete_no_match(trie):
    assert trie.autocomplete("xyz") == []


def test_autocomplete_empty_prefix_top_overall(trie):
    assert trie.autocomplete("", limit=3) == ["apple", "banana", "apply"]


def test_autocomplete_ties_alphabetical():
    t = Trie(["pear", "peach", "peak"])
    assert t.autocomplete("pea") == ["peach", "peak", "pear"]


def test_case_insensitive(trie):
    assert trie.search("APPLE") is True
    assert trie.autocomplete("APP")[0] == "apple"


def test_reinsert_adds_frequency(trie):
    assert trie.insert("band", 100) == 110
    assert trie.frequency("band") == 110
    assert trie.word_count == 6
    assert trie.autocomplete("ban")[0] == "band"


def test_frequency_missing_is_zero(trie):
    assert trie.frequency("zebra") == 0
    assert trie.frequency("appl") == 0


def test_delete(trie):
    assert trie.delete("apple") is True
    assert trie.search("apple") is False
    assert trie.word_count == 5
    assert trie.autocomplete("app") == ["apply", "app", "application"]
    assert trie.delete("apple") is False


def test_delete_prefix_word_keeps_longer(trie):
    assert trie.delete("app") is True
    assert trie.search("apple") is True
    assert trie.starts_with("app") is True


def test_delete_prunes_branch(trie):
    trie.delete("banana")
    trie.delete("band")
    assert trie.starts_with("ban") is False


def test_word_count_and_len(trie):
    assert trie.word_count == 6
    assert len(trie) == 6
    assert len(Trie()) == 0


def test_validation(trie):
    with pytest.raises(ValueError):
        trie.insert("")
    with pytest.raises(ValueError):
        trie.insert("   ")
    with pytest.raises(TypeError):
        trie.insert(123)
    with pytest.raises(ValueError):
        trie.insert("ok", 0)
    with pytest.raises(TypeError):
        trie.insert("ok", 1.5)
    with pytest.raises(ValueError):
        trie.autocomplete("app", limit=0)
    with pytest.raises(TypeError):
        trie.autocomplete(5)
