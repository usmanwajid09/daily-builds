import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for anagram_solver.anagrams."""

import pytest

from anagram_solver.anagrams import (
    WORD_LIST,
    build_index,
    find_anagram_groups,
    find_anagrams,
    is_anagram,
)


def test_word_list_has_at_least_200_words():
    assert len(WORD_LIST) >= 200
    assert len(set(WORD_LIST)) == len(WORD_LIST)  # no duplicates
    assert all(word.isalpha() and word.islower() for word in WORD_LIST)


def test_listen_anagrams():
    assert find_anagrams("listen") == ["enlist", "inlets", "silent", "tinsel"]


def test_race_anagrams():
    assert find_anagrams("race") == ["acre", "care"]


def test_stop_anagrams():
    assert find_anagrams("stop") == ["post", "pots", "spot", "tops"]


def test_word_with_no_anagrams():
    assert find_anagrams("zebra") == []


def test_query_itself_is_excluded():
    assert "listen" not in find_anagrams("listen")
    assert "race" not in find_anagrams("race")


def test_case_insensitive_query():
    assert find_anagrams("LISTEN") == find_anagrams("listen")


def test_is_anagram_true_cases():
    assert is_anagram("listen", "silent")
    assert is_anagram("race", "care")
    assert is_anagram("night", "thing")


def test_is_anagram_no_false_positives():
    assert not is_anagram("hello", "world")
    assert not is_anagram("listen", "listens")  # different lengths
    assert not is_anagram("race", "race")  # a word is not its own anagram


def test_anagram_groups_contain_listen_group():
    groups = find_anagram_groups()
    assert ["enlist", "inlets", "listen", "silent", "tinsel"] in groups


def test_anagram_groups_min_size():
    groups = find_anagram_groups(min_size=4)
    assert all(len(group) >= 4 for group in groups)
    assert groups  # at least one group of 4+ exists


def test_anagram_groups_sorted_longest_first():
    groups = find_anagram_groups()
    sizes = [len(group) for group in groups]
    assert sizes == sorted(sizes, reverse=True)


def test_build_index_groups_by_sorted_letters():
    index = build_index(["cat", "act", "dog"])
    assert index["act"] == ["act", "cat"]
    assert index["dgo"] == ["dog"]


def test_rejects_empty_word():
    with pytest.raises(ValueError):
        find_anagrams("")


def test_rejects_non_alpha_word():
    with pytest.raises(ValueError):
        find_anagrams("lis3ten")


def test_rejects_non_string_word():
    with pytest.raises(TypeError):
        find_anagrams(42)


def test_rejects_min_size_below_two():
    with pytest.raises(ValueError):
        find_anagram_groups(min_size=1)
