"""Tests for coleman_liau_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import pytest

from coleman_liau_analyzer.coleman_liau_analyzer import (
    analyze_text,
    coleman_liau_index,
    count_letters,
    count_syllables,
    interpret_coleman_liau,
)

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def test_count_letters_ignores_non_letters():
    assert count_letters("Cat, dog! 123") == 6
    assert count_letters("") == 0
    with pytest.raises(ValueError):
        count_letters(None)


def test_syllable_helper_present():
    assert count_syllables("cat") == 1
    assert count_syllables("education") == 4
    with pytest.raises(ValueError):
        count_syllables("")


def test_manual_small_example():
    r = analyze_text("Cat dog. Bird fish.")
    assert r["words"] == 4
    assert r["sentences"] == 2
    assert r["letters"] == 14
    assert r["avg_letters_per_word"] == pytest.approx(3.5)
    assert r["letters_per_100_words"] == pytest.approx(350.0)
    assert r["sentences_per_100_words"] == pytest.approx(50.0)
    assert r["coleman_liau_index"] == pytest.approx(
        0.0588 * 350 - 0.296 * 50 - 15.8)


def test_simple_text_low_index():
    r = analyze_text(SIMPLE)
    assert r["coleman_liau_index"] < 6
    assert r["avg_letters_per_word"] < 4


def test_complex_text_higher_index():
    simple, complex_ = analyze_text(SIMPLE), analyze_text(COMPLEX)
    assert complex_["coleman_liau_index"] > simple["coleman_liau_index"]
    assert complex_["avg_letters_per_word"] > simple["avg_letters_per_word"]


def test_formula_recomputes_from_counts():
    r = analyze_text(COMPLEX)
    expected = (0.0588 * r["letters_per_100_words"]
                - 0.296 * r["sentences_per_100_words"] - 15.8)
    assert r["coleman_liau_index"] == pytest.approx(expected)


def test_longer_words_raise_index():
    short = analyze_text("The cat sat. The dog ran.")
    long_ = analyze_text("The elephant wandered. The rhinoceros charged.")
    assert long_["coleman_liau_index"] > short["coleman_liau_index"]


def test_more_sentences_lower_index():
    one = analyze_text("The cat sat on the mat and the dog ran in the sun today")
    many = analyze_text("The cat sat. On the mat. And the dog. Ran in sun. Today now.")
    assert many["coleman_liau_index"] < one["coleman_liau_index"]


def test_counts():
    r = analyze_text("The cat sat. The dog ran fast!")
    assert r["words"] == 7
    assert r["sentences"] == 2
    assert r["letters"] == 22


def test_interpret_bands():
    assert interpret_coleman_liau(0) == "below 1st grade"
    assert interpret_coleman_liau(4) == "elementary school"
    assert interpret_coleman_liau(7) == "middle school"
    assert interpret_coleman_liau(10) == "high school"
    assert interpret_coleman_liau(14) == "college"
    assert interpret_coleman_liau(18) == "graduate level"


def test_empty_and_wordless_raise():
    for bad in ["", "   ", "123 !!!"]:
        with pytest.raises(ValueError):
            analyze_text(bad)


def test_non_string_raises():
    with pytest.raises(ValueError):
        analyze_text(None)
    with pytest.raises(ValueError):
        analyze_text(3.5)


def test_single_sentence_no_punctuation():
    r = analyze_text("the cat sat on the mat")
    assert r["sentences"] == 1
    assert r["words"] == 6


def test_invalid_score_raises():
    with pytest.raises(ValueError):
        interpret_coleman_liau("high")
    with pytest.raises(ValueError):
        interpret_coleman_liau(math.nan)


def test_convenience_function_matches():
    assert coleman_liau_index(COMPLEX) == analyze_text(COMPLEX)["coleman_liau_index"]
