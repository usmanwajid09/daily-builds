"""Tests for palindrome_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from palindrome_analyzer.palindrome_analyzer import (
    analyze,
    count_palindromic_substrings,
    is_palindrome,
    longest_palindromic_substring,
    min_insertions,
    normalize,
)


def test_normalize():
    assert normalize("A man, a plan!") == "amanaplan"
    assert normalize("RaceCar") == "racecar"


def test_is_palindrome_word():
    assert is_palindrome("racecar")
    assert is_palindrome("level")
    assert not is_palindrome("hello")


def test_is_palindrome_phrase():
    assert is_palindrome("A man, a plan, a canal: Panama")
    assert is_palindrome("No lemon, no melon")
    assert not is_palindrome("A man, a plan, a canal: Panamas")


def test_is_palindrome_single_and_pair():
    assert is_palindrome("a")
    assert is_palindrome("aa")
    assert not is_palindrome("ab")


def test_longest_odd():
    assert longest_palindromic_substring("babad") == "bab"


def test_longest_even():
    assert longest_palindromic_substring("cbbd") == "bb"


def test_longest_whole_and_single():
    assert longest_palindromic_substring("racecar") == "racecar"
    assert longest_palindromic_substring("abc") == "a"
    assert longest_palindromic_substring("character") == "ara"


def test_count_palindromic_substrings():
    assert count_palindromic_substrings("aaa") == 6
    assert count_palindromic_substrings("abc") == 3
    assert count_palindromic_substrings("abba") == 6


def test_min_insertions_already():
    assert min_insertions("racecar") == 0
    assert min_insertions("a") == 0


def test_min_insertions_cases():
    assert min_insertions("ab") == 1
    assert min_insertions("abca") == 1
    assert min_insertions("abc") == 2
    assert min_insertions("abcd") == 3


def test_min_insertions_phrase():
    assert min_insertions("A man, a plan, a canal: Panama") == 0


def test_analyze():
    result = analyze("babad")
    assert result["normalized"] == "babad"
    assert result["is_palindrome"] is False
    assert result["longest_palindromic_substring"] == "bab"
    assert result["longest_length"] == 3
    assert result["min_insertions"] == 2


def test_validation():
    with pytest.raises(ValueError):
        is_palindrome("")
    with pytest.raises(ValueError):
        is_palindrome("!!! ???")
    with pytest.raises(ValueError):
        normalize(123)
    with pytest.raises(ValueError):
        min_insertions("a" * 201)
