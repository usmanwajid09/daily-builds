"""Tests for suffix_array."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from suffix_array.suffix_array import (
    build_suffix_array,
    count_occurrences,
    lcp_array,
    longest_repeated_substring,
    search,
    suffixes,
)


def test_banana_suffix_array():
    assert build_suffix_array("banana") == [5, 3, 1, 0, 4, 2]


def test_single_character():
    assert build_suffix_array("a") == [0]
    assert lcp_array("a") == [0]
    assert search("a", "a") == [0]


def test_all_same_character():
    assert build_suffix_array("aaaa") == [3, 2, 1, 0]
    assert lcp_array("aaaa") == [0, 1, 2, 3]


def test_suffixes_sorted():
    text = "mississippi"
    result = suffixes(text)
    assert result == sorted(text[i:] for i in range(len(text)))


def test_lcp_banana():
    assert lcp_array("banana") == [0, 1, 3, 0, 0, 2]


def test_lcp_matches_brute_force():
    text = "abababab"
    sa = build_suffix_array(text)
    for rank, value in enumerate(lcp_array(text, sa)):
        if rank == 0:
            assert value == 0
        else:
            a, b = text[sa[rank]:], text[sa[rank - 1]:]
            expected = 0
            while expected < min(len(a), len(b)) and a[expected] == b[expected]:
                expected += 1
            assert value == expected


def test_search_overlapping():
    assert search("banana", "ana") == [1, 3]
    assert search("aaaa", "aa") == [0, 1, 2]


def test_search_absent_and_too_long():
    assert search("banana", "xyz") == []
    assert search("banana", "bananas") == []


def test_search_whole_text():
    assert search("banana", "banana") == [0]


def test_count_occurrences():
    assert count_occurrences("mississippi", "ssi") == 2
    assert count_occurrences("mississippi", "z") == 0


def test_search_with_supplied_sa():
    sa = build_suffix_array("banana")
    assert search("banana", "na", sa) == [2, 4]


def test_longest_repeated_substring():
    assert longest_repeated_substring("banana") == ("ana", [1, 3])
    assert longest_repeated_substring("aaaa") == ("aaa", [0, 1])


def test_longest_repeated_none():
    assert longest_repeated_substring("abc") == ("", [])
    assert longest_repeated_substring("a") == ("", [])


def test_case_sensitive():
    assert build_suffix_array("aA") == [1, 0]  # uppercase sorts first
    assert search("aA", "A") == [1]


def test_validation():
    with pytest.raises(ValueError):
        build_suffix_array("")
    with pytest.raises(ValueError):
        build_suffix_array(None)
    with pytest.raises(ValueError):
        search("banana", "")
    with pytest.raises(ValueError):
        search("banana", 3)
    with pytest.raises(ValueError):
        lcp_array("banana", [0, 1, 2])          # not a permutation
    with pytest.raises(ValueError):
        search("banana", "ana", [0, 0, 1, 2, 3, 4])
    with pytest.raises(ValueError):
        suffixes("banana", "012345")
