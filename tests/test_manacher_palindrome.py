import pytest
from manacher_palindrome.manacher_palindrome import (
    ManacherPalindrome, count_palindromic_substrings, is_palindrome,
    longest_palindromic_substring, manacher_radii)


def brute_count(s):
    return sum(1 for i in range(len(s)) for j in range(i + 1, len(s) + 1)
               if s[i:j] == s[i:j][::-1])

def test_empty():
    assert longest_palindromic_substring("") == ""
    assert count_palindromic_substrings("") == 0
    assert manacher_radii("") == ([], [])

def test_single_char():
    assert longest_palindromic_substring("x") == "x"
    assert count_palindromic_substrings("x") == 1

def test_odd_palindrome():
    assert longest_palindromic_substring("babad") in ("bab", "aba")

def test_even_palindrome():
    assert longest_palindromic_substring("cbbd") == "bb"

def test_whole_string():
    assert longest_palindromic_substring("racecar") == "racecar"

def test_no_long_palindrome():
    assert len(longest_palindromic_substring("abcd")) == 1
    assert count_palindromic_substrings("abcd") == 4

def test_count_aaa():
    assert count_palindromic_substrings("aaa") == 6

def test_count_matches_brute():
    for s in ["abba", "forgeeksskeegfor", "aabbaa", "xyzzy", "aaaa"]:
        assert count_palindromic_substrings(s) == brute_count(s)

def test_radii_known():
    d1, d2 = manacher_radii("abba")
    assert d1 == [1, 1, 1, 1]
    assert d2 == [0, 0, 2, 0]

def test_longest_is_palindrome_and_substring():
    s = "forgeeksskeegfor"
    result = longest_palindromic_substring(s)
    assert result == "geeksskeeg" and result in s

def test_is_palindrome():
    assert is_palindrome("level") and is_palindrome("")
    assert not is_palindrome("levels")

def test_class_wrapper():
    m = ManacherPalindrome("abba")
    assert m.longest() == "abba"
    assert m.count() == brute_count("abba")

def test_invalid_input():
    with pytest.raises(ValueError):
        longest_palindromic_substring(123)
    with pytest.raises(ValueError):
        count_palindromic_substrings(None)
