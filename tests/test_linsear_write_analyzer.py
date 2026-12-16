"""Tests for linsear_write_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from linsear_write_analyzer.linsear_write_analyzer import (
    analyze_text,
    count_easy_hard,
    count_syllables,
    interpret_linsear_write,
    is_hard_word,
    linsear_write_from_counts,
    linsear_write_score,
    make_samples,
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
        count_syllables("")


def test_hard_word_threshold():
    assert is_hard_word("cat") is False
    assert is_hard_word("table") is False
    assert is_hard_word("university") is True


def test_count_easy_hard():
    assert count_easy_hard(["the", "cat", "university"]) == (2, 1)
    with pytest.raises(ValueError):
        count_easy_hard([])
    with pytest.raises(ValueError):
        count_easy_hard("the cat")


def test_from_counts_low_branch():
    # raw = 3/1 = 3 <= 20 -> (3 - 2) / 2
    assert linsear_write_from_counts(3, 0, 1) == pytest.approx(0.5)
    # raw = (1 + 9)/1 = 10 -> (10 - 2) / 2
    assert linsear_write_from_counts(1, 3, 1) == pytest.approx(4.0)


def test_from_counts_high_branch():
    # raw = 30/1 = 30 > 20 -> 30 / 2
    assert linsear_write_from_counts(0, 10, 1) == pytest.approx(15.0)
    # raw exactly 20 stays on the low branch: (20 - 2) / 2
    assert linsear_write_from_counts(20, 0, 1) == pytest.approx(9.0)


def test_from_counts_validation():
    for bad in [(1, 1, 0), (0, 0, 1), (-1, 1, 1), ("x", 1, 1)]:
        with pytest.raises(ValueError):
            linsear_write_from_counts(*bad)


def test_simple_text_all_easy():
    r = analyze_text(SIMPLE)
    assert r["hard_words"] == 0
    assert r["easy_words"] == r["words"]
    assert r["sample_count"] == 1
    assert r["grade_level"] < 5


def test_complex_scores_higher():
    assert analyze_text(COMPLEX)["grade_level"] > analyze_text(SIMPLE)["grade_level"]
    assert analyze_text(COMPLEX)["hard_words"] > 10


def test_score_function_matches_analyze():
    assert linsear_write_score(COMPLEX) == pytest.approx(
        analyze_text(COMPLEX)["grade_level"])


def test_samples_split_at_100_words():
    text = " ".join(["The cat sat on the mat today."] * 40)  # 7 words each
    samples = make_samples(text)
    assert len(samples) >= 2
    assert len(samples[0]["words"]) >= 100
    assert sum(len(s["words"]) for s in samples) == 280


def test_samples_custom_size_and_validation():
    samples = make_samples(SIMPLE, sample_words=5)
    assert len(samples) >= 2
    with pytest.raises(ValueError):
        make_samples(SIMPLE, sample_words=0)


def test_long_text_averages_samples():
    text = " ".join(["The cat sat on the mat today."] * 40)
    r = analyze_text(text)
    grades = [s["grade_level"] for s in r["samples"]]
    assert r["grade_level"] == pytest.approx(sum(grades) / len(grades))


def test_interpret_bands():
    assert "elementary" in interpret_linsear_write(3)
    assert "high school" in interpret_linsear_write(10)
    assert "graduate" in interpret_linsear_write(20)
    with pytest.raises(ValueError):
        interpret_linsear_write("high")


def test_hard_words_raise_grade():
    easy = analyze_text("We go to school each day. We play with our friends.")
    hard = analyze_text("We go to university each day. We play with acquaintances.")
    assert hard["grade_level"] > easy["grade_level"]


def test_empty_and_invalid_text():
    for bad in ["", "   ", "!!! ???", None, 42]:
        with pytest.raises(ValueError):
            analyze_text(bad)
