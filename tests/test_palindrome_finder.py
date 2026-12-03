import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Tests for palindrome_finder.palindromes."""

import pytest

from palindrome_finder.palindromes import (
    all_palindromic_substrings,
    count_palindromic_substrings,
    is_palindrome_sentence,
    longest_palindromic_substring,
)


def test_babad_returns_bab():
    assert longest_palindromic_substring("babad") == "bab"


def test_whole_string_palindrome():
    assert longest_palindromic_substring("racecar") == "racecar"


def test_even_length_palindrome():
    assert longest_palindromic_substring("forgeeksskeegfor") == "geeksskeeg"


def test_single_character():
    assert longest_palindromic_substring("x") == "x"


def test_no_palindrome_longer_than_one():
    assert longest_palindromic_substring("abc") == "a"


def test_longest_result_is_palindrome():
    for text in ("babad", "abacdfgdcaba", "forgeeksskeegfor", "banana"):
        result = longest_palindromic_substring(text)
        assert result == result[::-1]
        assert result in text


def test_all_substrings_of_babad():
    assert all_palindromic_substrings("babad") == ["aba", "bab"]


def test_all_substrings_of_ababa():
    assert all_palindromic_substrings("ababa") == ["ababa", "aba", "bab"]


def test_all_substrings_min_length():
    assert all_palindromic_substrings("ababa", min_length=5) == ["ababa"]
    assert all_palindromic_substrings("abc", min_length=3) == []


def test_all_substrings_sorted_longest_first():
    result = all_palindromic_substrings("ababa")
    lengths = [len(s) for s in result]
    assert lengths == sorted(lengths, reverse=True)


def test_count_palindromic_substrings():
    assert count_palindromic_substrings("ababa") == 3
    assert count_palindromic_substrings("abc") == 0


def test_sentence_palindrome_classic():
    assert is_palindrome_sentence("A man, a plan, a canal: Panama")


def test_sentence_palindrome_question():
    assert is_palindrome_sentence("Was it a car or a cat I saw?")


def test_sentence_not_palindrome():
    assert not is_palindrome_sentence("Hello world")


def test_sentence_single_word():
    assert is_palindrome_sentence("Racecar")


def test_rejects_empty_text():
    with pytest.raises(ValueError):
        longest_palindromic_substring("")
    with pytest.raises(ValueError):
        is_palindrome_sentence("")


def test_rejects_non_string():
    with pytest.raises(TypeError):
        longest_palindromic_substring(123)


def test_rejects_punctuation_only_sentence():
    with pytest.raises(ValueError):
        is_palindrome_sentence("!!!")
