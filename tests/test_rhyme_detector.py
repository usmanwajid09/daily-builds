"""Tests for rhyme_detector."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from rhyme_detector import do_rhyme, find_rhymes, rhyme_key, rhyme_scheme


def test_dictionary_rhymes():
    assert do_rhyme("cat", "hat")
    assert do_rhyme("light", "night")
    assert do_rhyme("love", "dove")
    assert do_rhyme("blue", "true")


def test_slant_and_non_rhymes():
    assert not do_rhyme("love", "move")
    assert not do_rhyme("cat", "dog")
    assert not do_rhyme("day", "night")


def test_identical_word_is_not_a_rhyme():
    assert not do_rhyme("cat", "Cat")


def test_suffix_fallback():
    assert do_rhyme("cake", "bake")       # silent e stripped
    assert do_rhyme("singing", "ringing")  # unknown words, same ending
    assert rhyme_key("light") == "AYT"


def test_find_rhymes():
    assert find_rhymes("light", ["night", "day", "bright", "stone"]) == ["night", "bright"]
    assert find_rhymes("cat", []) == []


def test_scheme_abab():
    poem = ["through the day", "evening light", "made my way", "stars of night"]
    assert rhyme_scheme(poem) == "ABAB"


def test_scheme_aabb_and_abba():
    assert rhyme_scheme(["a cat", "a hat", "the day", "my way"]) == "AABB"
    assert rhyme_scheme(["the day", "the light", "the night", "my way"]) == "ABBA"


def test_scheme_all_distinct_and_string_input():
    assert rhyme_scheme("a cat\nthe day\nthe moon") == "ABC"
    assert rhyme_scheme(["one cat"]) == "A"


def test_validation_errors():
    with pytest.raises(ValueError):
        do_rhyme("", "cat")
    with pytest.raises(ValueError):
        rhyme_key("two words")
    with pytest.raises(TypeError):
        do_rhyme(1, "cat")
    with pytest.raises(TypeError):
        find_rhymes("cat", "hat")
    with pytest.raises(ValueError):
        rhyme_scheme([])
    with pytest.raises(ValueError):
        rhyme_scheme(["123 !!!"])
    with pytest.raises(TypeError):
        rhyme_scheme(42)


def test_more_dictionary_pairs():
    assert do_rhyme("moon", "soon")
    assert do_rhyme("tree", "sea")
    assert do_rhyme("heart", "part")
    assert not do_rhyme("rain", "again")


def test_punctuation_and_case_ignored():
    assert do_rhyme("Cat,", "hat!")
    assert rhyme_scheme(["the DAY.", "the light!", "my way", "the night"]) == "ABAB"


def test_scheme_reuses_earliest_label():
    assert rhyme_scheme(["a cat", "the day", "a hat", "my way", "a bat"]) == "ABABA"
