"""Tests for text_normalizer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from text_normalizer import TextNormalizer, normalize, number_to_words


def test_basic_lowercase_and_whitespace():
    assert normalize("  HELLO   World  ") == "hello world"


def test_contraction_expansion():
    assert normalize("I can't believe it's true") == "i cannot believe it is true"
    assert normalize("Don't shout") == "do not shout"


def test_contraction_disabled():
    custom = TextNormalizer(expand_contractions=False)
    assert custom.normalize("I can't wait") == "i can't wait"


def test_numbers_to_words():
    assert normalize("I have 42 apples and 7 oranges") == "i have forty-two apples and seven oranges"


def test_number_to_words_boundaries():
    assert number_to_words(0) == "zero"
    assert number_to_words(19) == "nineteen"
    assert number_to_words(20) == "twenty"
    assert number_to_words(99) == "ninety-nine"
    assert number_to_words(100) == "one hundred"
    assert number_to_words(115) == "one hundred fifteen"
    assert number_to_words(999) == "nine hundred ninety-nine"


def test_number_to_words_out_of_range():
    with pytest.raises(ValueError):
        number_to_words(1000)
    with pytest.raises(ValueError):
        number_to_words(-1)


def test_number_to_words_non_int():
    with pytest.raises(TypeError):
        number_to_words(3.5)
    with pytest.raises(TypeError):
        number_to_words("42")


def test_large_numbers_left_alone():
    assert normalize("Year 2024 was big") == "year 2024 was big"


def test_unicode_cleanup():
    assert normalize("I\u2019ve got 3 cats\u2014cute ones\u2026") == "i have got three cats-cute ones."
    assert normalize("\u201cHello\u201d") == '"hello"'


def test_repeated_punctuation_collapsed():
    assert normalize("Wow!!! Really???") == "wow! really?"


def test_sentence_case():
    assert normalize("hello world. this is a test.", case="sentence") == "Hello world. This is a test."


def test_title_and_upper_case():
    assert normalize("hello world", case="title") == "Hello World"
    assert normalize("hello world", case="upper") == "HELLO WORLD"


def test_invalid_case():
    with pytest.raises(ValueError):
        normalize("hello", case="weird")


def test_remove_punctuation():
    custom = TextNormalizer(remove_punctuation=True)
    assert custom.normalize("Hello, world! How are you?") == "hello world how are you"


def test_strip_accents():
    custom = TextNormalizer(strip_accents=True)
    assert custom.normalize("Caf\u00e9 r\u00e9sum\u00e9") == "cafe resume"


def test_empty_string_raises():
    with pytest.raises(ValueError):
        normalize("")
    with pytest.raises(ValueError):
        normalize("   \n  ")


def test_non_string_raises():
    with pytest.raises(TypeError):
        normalize(123)
    with pytest.raises(TypeError):
        normalize(None)
