"""Tests for syllable_counter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from syllable_counter import check_haiku, count_line, count_syllables, is_haiku


@pytest.mark.parametrize("word,expected", [
    ("cat", 1), ("cake", 1), ("hello", 2), ("table", 2), ("bottle", 2),
    ("happy", 2), ("yellow", 2), ("beautiful", 3), ("computer", 3),
    ("syllable", 3), ("haiku", 2), ("walked", 1), ("watches", 2),
])
def test_common_words(word, expected):
    assert count_syllables(word) == expected


def test_exceptions():
    assert count_syllables("poem") == 2
    assert count_syllables("science") == 2
    assert count_syllables("business") == 2


def test_case_punctuation_and_hyphen():
    assert count_syllables("Hello,") == 2
    assert count_syllables("well-known") == 2


def test_count_line():
    assert count_line("An old silent pond") == 5
    assert count_line("A frog jumps into the pond") == 7


def test_valid_haiku():
    lines = ["An old silent pond", "A frog jumps into the pond", "Splash silence again"]
    result = check_haiku(lines)
    assert result.counts == (5, 7, 5)
    assert result.is_haiku and is_haiku("\n".join(lines))


def test_invalid_haiku_counts():
    result = check_haiku(["cat", "the cat sat", "dog"])
    assert result.counts == (1, 3, 1)
    assert not result.is_haiku


def test_validation_errors():
    with pytest.raises(ValueError):
        count_syllables("")
    with pytest.raises(ValueError):
        count_syllables("abc123")
    with pytest.raises(TypeError):
        count_syllables(42)
    with pytest.raises(ValueError):
        count_line("   ")
    with pytest.raises(ValueError, match="exactly 3"):
        check_haiku(["only", "two"])
    with pytest.raises(TypeError):
        check_haiku(123)
