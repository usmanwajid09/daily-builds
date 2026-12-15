"""Tests for dale_chall_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import pytest

from dale_chall_analyzer.dale_chall_analyzer import (
    FAMILIAR_WORDS,
    analyze_text,
    count_syllables,
    dale_chall_score,
    find_difficult_words,
    interpret_dale_chall,
    is_familiar_word,
)

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def test_familiar_list_size():
    assert len(FAMILIAR_WORDS) >= 300
    assert "the" in FAMILIAR_WORDS
    assert "cat" in FAMILIAR_WORDS


def test_is_familiar_common_words():
    assert is_familiar_word("cat") is True
    assert is_familiar_word("The") is True
    assert is_familiar_word("home") is True


def test_is_familiar_inflections():
    assert is_familiar_word("books") is True
    assert is_familiar_word("walked") is True
    assert is_familiar_word("walking") is True


def test_difficult_words_not_familiar():
    assert is_familiar_word("photosynthesis") is False
    assert is_familiar_word("bureaucracy") is False
    assert is_familiar_word("interdisciplinary") is False


def test_is_familiar_invalid():
    with pytest.raises(ValueError):
        is_familiar_word("")
    with pytest.raises(ValueError):
        is_familiar_word(None)


def test_syllable_helper_present():
    assert count_syllables("cat") == 1
    assert count_syllables("education") == 4


def test_find_difficult_words():
    found = find_difficult_words("The cat studied photosynthesis today.")
    assert "photosynthesis" in found
    assert "cat" not in found


def test_simple_text_no_difficult_words():
    r = analyze_text(SIMPLE)
    assert r["difficult_word_count"] == 0
    assert r["percent_difficult_words"] == 0.0
    assert r["adjusted_score"] == pytest.approx(r["raw_score"])
    assert r["interpretation"] == "4th grade or below"


def test_complex_text_many_difficult():
    r = analyze_text(COMPLEX)
    assert r["percent_difficult_words"] > 5
    assert r["adjusted_score"] > analyze_text(SIMPLE)["adjusted_score"]
    assert r["adjusted_score"] > 9


def test_adjustment_applied_over_five_percent():
    r = analyze_text(COMPLEX)
    assert r["adjusted_score"] == pytest.approx(r["raw_score"] + 3.6365)


def test_formula_recomputes_from_counts():
    r = analyze_text(COMPLEX)
    raw = 0.1579 * r["percent_difficult_words"] + 0.0496 * r["avg_sentence_length"]
    assert r["raw_score"] == pytest.approx(raw)
    assert r["difficult_ratio"] == pytest.approx(
        r["difficult_word_count"] / r["words"])


def test_unique_difficult_words_sorted():
    r = analyze_text("Photosynthesis bureaucracy photosynthesis.")
    assert r["unique_difficult_words"] == ["bureaucracy", "photosynthesis"]
    assert r["difficult_word_count"] == 3


def test_interpret_bands():
    assert interpret_dale_chall(4.9) == "4th grade or below"
    assert interpret_dale_chall(5.5) == "5th-6th grade"
    assert interpret_dale_chall(6.5) == "7th-8th grade"
    assert interpret_dale_chall(7.5) == "9th-10th grade"
    assert interpret_dale_chall(8.5) == "11th-12th grade"
    assert interpret_dale_chall(9.5) == "college"
    assert interpret_dale_chall(10.5) == "college graduate"


def test_empty_and_wordless_raise():
    for bad in ["", "   ", "123 !!!"]:
        with pytest.raises(ValueError):
            analyze_text(bad)


def test_non_string_and_invalid_score_raise():
    with pytest.raises(ValueError):
        analyze_text(None)
    with pytest.raises(ValueError):
        interpret_dale_chall(math.inf)


def test_convenience_function_matches():
    assert dale_chall_score(COMPLEX) == analyze_text(COMPLEX)["adjusted_score"]
