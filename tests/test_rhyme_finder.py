"""Tests for rhyme_finder."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from rhyme_finder.rhyme_finder import (
    analyze_poem,
    end_word,
    find_rhymes,
    is_perfect_rhyme,
    is_slant_rhyme,
    rhyme_key,
    rhyme_scheme,
    rhyme_type,
)


def test_rhyme_key_simple():
    assert rhyme_key("cat") == "at"
    assert rhyme_key("hat") == "at"


def test_rhyme_key_silent_e():
    assert rhyme_key("cake") == "ak"
    assert rhyme_key("bake") == "ak"


def test_rhyme_key_vowel_cluster():
    assert rhyme_key("night") == "ight"
    assert rhyme_key("day") == "ay"
    assert rhyme_key("rain") == "ain"


def test_rhyme_key_y_fallback_and_no_vowel():
    assert rhyme_key("sky") == "y"
    assert rhyme_key("brr") == "brr"


def test_rhyme_key_case_and_punct():
    assert rhyme_key("Cat.") == "at"


def test_perfect_and_identical():
    assert rhyme_type("cat", "hat") == "perfect"
    assert rhyme_type("cat", "cat") == "identical"
    assert is_perfect_rhyme("door", "more")


def test_slant_shared_vowel():
    assert rhyme_type("cat", "cap") == "slant"
    assert is_slant_rhyme("cat", "cap")
    assert not is_perfect_rhyme("cat", "cap")


def test_slant_shared_coda():
    assert rhyme_type("cat", "bit") == "slant"


def test_no_rhyme():
    assert rhyme_type("cat", "dog") == "none"
    assert not is_slant_rhyme("cat", "hat")


def test_find_rhymes():
    words = ["cat", "hat", "cap", "dog", "flat", "hat"]
    assert find_rhymes("cat", words) == ["hat", "flat"]
    assert find_rhymes("cat", words, include_slant=True) == ["hat", "cap", "flat"]


def test_end_word():
    assert end_word("The cat sat by the door.") == "door"
    assert end_word("...falling rain!") == "rain"


def test_rhyme_scheme_abab():
    poem = ["by the door", "falling rain", "mice and more", "wind and rain"]
    assert rhyme_scheme(poem) == "ABAB"


def test_rhyme_scheme_aabb_and_string_input():
    assert rhyme_scheme("a cat\na hat\na dog\na log") == "AABB"


def test_analyze_poem():
    result = analyze_poem(["by the door", "falling rain", "mice and more"])
    assert result["scheme"] == "ABA"
    assert result["end_words"] == ["door", "rain", "more"]
    assert result["rhyming_pairs"] == [(0, 2)]
    assert result["rhyming_line_fraction"] == pytest.approx(2 / 3)


def test_validation():
    with pytest.raises(ValueError):
        rhyme_key("")
    with pytest.raises(ValueError):
        rhyme_key("cat123")
    with pytest.raises(ValueError):
        rhyme_key(42)
    with pytest.raises(ValueError):
        find_rhymes("cat", "hat")
    with pytest.raises(ValueError):
        rhyme_scheme([])
    with pytest.raises(ValueError):
        end_word("123 !!!")
