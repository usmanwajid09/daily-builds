"""Tests for flesch_kincaid_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import pytest

from flesch_kincaid_analyzer.flesch_kincaid_analyzer import (
    analyze_text,
    count_syllables,
    flesch_kincaid_grade,
    flesch_reading_ease,
    interpret_grade,
    interpret_reading_ease,
    split_sentences,
    tokenize_words,
)

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def test_syllables_short_words():
    assert count_syllables("cat") == 1
    assert count_syllables("the") == 1
    assert count_syllables("make") == 1
    assert count_syllables("hello") == 2
    assert count_syllables("simple") == 2
    assert count_syllables("table") == 2


def test_syllables_long_words():
    assert count_syllables("beautiful") == 3
    assert count_syllables("education") == 4
    assert count_syllables("university") == 5
    assert count_syllables("readability") == 5


def test_syllables_invalid():
    with pytest.raises(ValueError):
        count_syllables("")
    with pytest.raises(ValueError):
        count_syllables("123")
    with pytest.raises(ValueError):
        count_syllables(None)


def test_tokenize_and_split():
    assert tokenize_words("Hello, world! It's fine.") == ["Hello", "world", "It's", "fine"]
    assert len(split_sentences("One. Two! Three?")) == 3
    assert len(split_sentences("No terminal punctuation")) == 1


def test_simple_text_is_easy():
    r = analyze_text(SIMPLE)
    assert r["reading_ease"] > 90
    assert r["grade_level"] < 1
    assert r["reading_ease_interpretation"] == "very easy (5th grade)"


def test_complex_text_is_harder():
    simple, complex_ = analyze_text(SIMPLE), analyze_text(COMPLEX)
    assert complex_["reading_ease"] < simple["reading_ease"]
    assert complex_["grade_level"] > simple["grade_level"]
    assert complex_["grade_level"] > 12


def test_formulas_recompute_from_counts():
    r = analyze_text(COMPLEX)
    asl = r["words"] / r["sentences"]
    asw = r["syllables"] / r["words"]
    assert r["avg_sentence_length"] == pytest.approx(asl)
    assert r["reading_ease"] == pytest.approx(206.835 - 1.015 * asl - 84.6 * asw)
    assert r["grade_level"] == pytest.approx(0.39 * asl + 11.8 * asw - 15.59)


def test_counts():
    r = analyze_text("The cat sat. The dog ran fast!")
    assert r["words"] == 7
    assert r["sentences"] == 2
    assert r["syllables"] == 7


def test_interpret_reading_ease_bands():
    assert interpret_reading_ease(95).startswith("very easy")
    assert interpret_reading_ease(85).startswith("easy")
    assert interpret_reading_ease(65).startswith("standard")
    assert interpret_reading_ease(40).startswith("difficult")
    assert interpret_reading_ease(10).startswith("very difficult")


def test_interpret_grade_bands():
    assert interpret_grade(0) == "below 1st grade"
    assert interpret_grade(4) == "elementary school"
    assert interpret_grade(7) == "middle school"
    assert interpret_grade(10) == "high school"
    assert interpret_grade(14) == "college"
    assert interpret_grade(18) == "graduate level"


def test_empty_and_wordless_raise():
    for bad in ["", "   ", "123 !!! ..."]:
        with pytest.raises(ValueError):
            analyze_text(bad)


def test_non_string_raises():
    with pytest.raises(ValueError):
        analyze_text(None)
    with pytest.raises(ValueError):
        analyze_text(42)


def test_single_sentence_without_punctuation():
    r = analyze_text("the cat sat on the mat")
    assert r["sentences"] == 1
    assert r["words"] == 6


def test_interpret_invalid_score():
    with pytest.raises(ValueError):
        interpret_reading_ease("high")
    with pytest.raises(ValueError):
        interpret_grade(math.inf)


def test_convenience_functions_match():
    assert flesch_reading_ease(SIMPLE) == analyze_text(SIMPLE)["reading_ease"]
    assert flesch_kincaid_grade(SIMPLE) == analyze_text(SIMPLE)["grade_level"]
