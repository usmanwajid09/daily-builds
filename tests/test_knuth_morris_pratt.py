"""Tests for knuth_morris_pratt."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from knuth_morris_pratt.knuth_morris_pratt import (
    build_lps,
    count_occurrences,
    find_all,
    find_first,
)


def test_lps_classic():
    assert build_lps("ABABCABAB") == [0, 0, 1, 2, 0, 1, 2, 3, 4]


def test_lps_repeated():
    assert build_lps("aaaa") == [0, 1, 2, 3]
    assert build_lps("ababaca") == [0, 0, 1, 2, 3, 0, 1]


def test_lps_no_repeats():
    assert build_lps("abcd") == [0, 0, 0, 0]
    assert build_lps("a") == [0]


def test_find_all_classic():
    assert find_all("ABABDABACDABABCABAB", "ABABCABAB") == [10]


def test_find_all_overlapping():
    assert find_all("aaaa", "aa") == [0, 1, 2]
    assert find_all("ababab", "abab") == [0, 2]


def test_find_all_multiple():
    assert find_all("the cat sat on the mat", "the") == [0, 15]
    assert find_all("abcabcabc", "abc") == [0, 3, 6]


def test_find_all_no_match():
    assert find_all("hello", "xyz") == []
    assert find_all("", "a") == []


def test_pattern_longer_than_text():
    assert find_all("ab", "abc") == []


def test_whole_text_match():
    assert find_all("exact", "exact") == [0]


def test_single_char_pattern():
    assert find_all("banana", "a") == [1, 3, 5]


def test_case_sensitive():
    assert find_all("Hello hello", "hello") == [6]


def test_find_first():
    assert find_first("hello world", "world") == 6
    assert find_first("hello", "xyz") == -1
    assert find_first("aaaa", "aa") == 0


def test_count_occurrences():
    assert count_occurrences("aaaa", "aa") == 3
    assert count_occurrences("hello", "z") == 0


def test_matches_naive_search():
    import random
    rng = random.Random(3)
    for _ in range(50):
        text = "".join(rng.choice("ab") for _ in range(40))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = [i for i in range(len(text) - len(pattern) + 1)
                    if text[i:i + len(pattern)] == pattern]
        assert find_all(text, pattern) == expected


def test_empty_pattern_raises():
    with pytest.raises(ValueError):
        find_all("hello", "")
    with pytest.raises(ValueError):
        build_lps("")
    with pytest.raises(ValueError):
        count_occurrences("hello", "")


def test_non_string_raises():
    with pytest.raises(TypeError):
        find_all(123, "a")
    with pytest.raises(TypeError):
        find_all("hello", None)
    with pytest.raises(TypeError):
        build_lps(["a"])
