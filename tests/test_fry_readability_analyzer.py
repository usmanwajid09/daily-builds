"""Tests for fry_readability_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from fry_readability_analyzer.fry_readability_analyzer import (
    analyze_text,
    count_syllables,
    estimate_fry_grade,
    fry_score,
    in_graph_range,
    interpret_fry,
)

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def test_syllable_counts():
    assert count_syllables("cat") == 1
    assert count_syllables("table") == 2
    assert count_syllables("education") == 4
    with pytest.raises(ValueError):
        count_syllables("123")


def test_estimate_known_points():
    # Linear fit: 0.18*syllables - 0.30*sentences - 14.2
    assert estimate_fry_grade(115, 15) == pytest.approx(2.0)
    assert estimate_fry_grade(145, 5) == pytest.approx(10.4)


def test_estimate_monotonic_in_syllables():
    assert estimate_fry_grade(140, 8) > estimate_fry_grade(120, 8)


def test_estimate_monotonic_in_sentences():
    # More (shorter) sentences per 100 words -> easier.
    assert estimate_fry_grade(130, 15) < estimate_fry_grade(130, 5)


def test_estimate_clamped():
    assert estimate_fry_grade(100, 25) == 1.0
    assert estimate_fry_grade(182, 2.5) == 17.0


def test_estimate_validation():
    for bad in [(0, 10), (120, 0), (-5, 10), ("x", 10)]:
        with pytest.raises(ValueError):
            estimate_fry_grade(*bad)


def test_in_graph_range():
    assert in_graph_range(130, 8) is True
    assert in_graph_range(100, 8) is False
    assert in_graph_range(130, 30) is False
    with pytest.raises(ValueError):
        in_graph_range(0, 8)


def test_simple_text_low_grade():
    r = analyze_text(SIMPLE)
    assert r["grade_level"] <= 3
    assert r["syllables_per_100_words"] < 120


def test_complex_scores_higher():
    simple = analyze_text(SIMPLE)
    complex_ = analyze_text(COMPLEX)
    assert complex_["grade_estimate"] > simple["grade_estimate"]
    assert complex_["syllables_per_100_words"] > simple["syllables_per_100_words"]
    assert complex_["grade_level"] >= 10


def test_per_100_scaling():
    r = analyze_text("The cat sat. The dog ran.")  # 6 words, 2 sentences
    assert r["sentences_per_100_words"] == pytest.approx(200 / 6)
    assert r["syllables"] == 6
    assert r["syllables_per_100_words"] == pytest.approx(100.0)


def test_score_function_matches_analyze():
    assert fry_score(COMPLEX) == pytest.approx(
        analyze_text(COMPLEX)["grade_estimate"])


def test_grade_level_is_rounded_estimate():
    r = analyze_text(COMPLEX)
    assert r["grade_level"] == round(r["grade_estimate"])


def test_interpret_bands():
    assert "elementary" in interpret_fry(3)
    assert "high school" in interpret_fry(10)
    assert "college graduate" in interpret_fry(17)
    with pytest.raises(ValueError):
        interpret_fry("high")


def test_harder_words_raise_grade():
    easy = analyze_text("We go to school each day. We play with our friends at home.")
    hard = analyze_text("We go to university each day. We play with acquaintances at home.")
    assert hard["grade_estimate"] > easy["grade_estimate"]


def test_empty_and_invalid_text():
    for bad in ["", "   ", "!!! ???", None, 42]:
        with pytest.raises(ValueError):
            analyze_text(bad)
