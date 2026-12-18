"""Tests for anagram_checker."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from anagram_checker.anagram_checker import (
    analyze,
    find_anagrams,
    group_anagrams,
    is_anagram,
    is_near_anagram,
    letter_difference,
    signature,
)


def test_signature():
    assert signature("listen") == "eilnst"
    assert signature("Cat") == "act"


def test_signature_ignores_punct_and_digits():
    assert signature("a b! c2") == "abc"


def test_is_anagram_words():
    assert is_anagram("listen", "silent")
    assert is_anagram("stressed", "desserts")
    assert not is_anagram("listen", "listens")


def test_is_anagram_phrase():
    assert is_anagram("Dormitory", "dirty room")
    assert is_anagram("the eyes", "they see")


def test_is_anagram_identical():
    assert is_anagram("cat", "cat")


def test_letter_difference():
    assert letter_difference("listen", "silent") == {"only_in_a": "", "only_in_b": ""}
    assert letter_difference("cat", "cats") == {"only_in_a": "", "only_in_b": "s"}
    assert letter_difference("aab", "abb") == {"only_in_a": "a", "only_in_b": "b"}


def test_near_anagram_substitution():
    assert is_near_anagram("cat", "bat")
    assert is_near_anagram("listen", "listed")


def test_near_anagram_insertion():
    assert is_near_anagram("cat", "cats")
    assert is_near_anagram("cats", "cat")


def test_not_near_anagram():
    assert not is_near_anagram("cat", "cat")
    assert not is_near_anagram("cat", "act")   # exact anagram
    assert not is_near_anagram("cat", "dog")
    assert not is_near_anagram("cat", "catss")


def test_find_anagrams():
    words = ["silent", "dog", "enlist", "listen"]
    assert find_anagrams("listen", words) == ["silent", "enlist"]


def test_group_anagrams():
    groups = group_anagrams(["listen", "silent", "dog", "cat", "act"])
    assert groups == {"eilnst": ["listen", "silent"], "act": ["cat", "act"]}


def test_group_anagrams_min_group_one():
    groups = group_anagrams(["dog", "cat"], min_group=1)
    assert groups == {"dgo": ["dog"], "act": ["cat"]}


def test_analyze():
    result = analyze(["listen", "silent", "enlist", "dog"])
    assert result["word_count"] == 4
    assert result["group_count"] == 1
    assert result["largest_group"] == ["listen", "silent", "enlist"]
    assert result["grouped_fraction"] == pytest.approx(0.75)


def test_validation():
    with pytest.raises(ValueError):
        signature("")
    with pytest.raises(ValueError):
        signature("123 !!!")
    with pytest.raises(ValueError):
        is_anagram("cat", None)
    with pytest.raises(ValueError):
        group_anagrams("listen")
    with pytest.raises(ValueError):
        group_anagrams(["cat"], min_group=0)
    with pytest.raises(ValueError):
        analyze([])
