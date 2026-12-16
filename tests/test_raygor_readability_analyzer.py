"""Tests for raygor_readability_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from raygor_readability_analyzer.raygor_readability_analyzer import (
    analyze_text,
    count_syllables,
    estimate_raygor_grade,
    find_long_words,
    in_graph_range,
    interpret_raygor,
    is_long_word,
    raygor_score,
)

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def test_long_word_threshold():
    assert is_long_word("cat") is False
    assert is_long_word("books") is False       # 5 letters
    assert is_long_word("school") is True       # 6 letters
    assert is_long_word("university") is True


def test_long_word_ignores_apostrophes():
    assert is_long_word("don't") is False       # 4 letters
    with pytest.raises(ValueError):
        is_long_word("123")
    with pytest.raises(ValueError):
        is_long_word(None)


def test_syllable_helper_present():
    assert count_syllables("cat") == 1
    assert count_syllables("education") == 4


def test_find_long_words():
    found = find_long_words("The university students read books.")
    assert "university" in found
    assert "students" in found
    assert "books" not in found


def test_estimate_known_points():
    # Linear fit: 0.30*long - 0.25*sentences + 4.25
    assert estimate_raygor_grade(5, 15) == pytest.approx(2.0)
    assert estimate_raygor_grade(25, 5) == pytest.approx(10.5)


def test_estimate_monotonic():
    assert estimate_raygor_grade(30, 8) > estimate_raygor_grade(10, 8)
    # More (shorter) sentences per 100 words -> easier.
    assert estimate_raygor_grade(20, 15) < estimate_raygor_grade(20, 5)


def test_estimate_clamped():
    assert estimate_raygor_grade(0, 25) == 1.0
    assert estimate_raygor_grade(52, 2.5) == 17.0


def test_estimate_validation():
    for bad in [(-1, 10), (10, 0), ("x", 10), (10, float("inf"))]:
        with pytest.raises(ValueError):
            estimate_raygor_grade(*bad)


def test_in_graph_range():
    assert in_graph_range(20, 8) is True
    assert in_graph_range(60, 8) is False
    assert in_graph_range(20, 30) is False


def test_simple_text_no_long_words():
    r = analyze_text(SIMPLE)
    assert r["long_word_count"] == 0
    assert r["grade_level"] <= 3


def test_complex_scores_higher():
    simple = analyze_text(SIMPLE)
    complex_ = analyze_text(COMPLEX)
    assert complex_["grade_estimate"] > simple["grade_estimate"]
    assert complex_["long_word_count"] > 15
    assert complex_["grade_level"] >= 10


def test_per_100_scaling():
    r = analyze_text("The university is big. The school is old.")  # 8 words
    assert r["long_word_count"] == 2  # university, school
    assert r["long_words_per_100_words"] == pytest.approx(200 / 8)
    assert r["sentences_per_100_words"] == pytest.approx(200 / 8)


def test_score_function_matches_analyze():
    assert raygor_score(COMPLEX) == pytest.approx(
        analyze_text(COMPLEX)["grade_estimate"])


def test_interpret_bands():
    assert "elementary" in interpret_raygor(3)
    assert "high school" in interpret_raygor(10)
    assert "college graduate" in interpret_raygor(17)
    with pytest.raises(ValueError):
        interpret_raygor("high")


def test_empty_and_invalid_text():
    for bad in ["", "   ", "!!! ???", None, 42]:
        with pytest.raises(ValueError):
            analyze_text(bad)
