"""Tests for spache_readability_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from spache_readability_analyzer.spache_readability_analyzer import (
    FAMILIAR_WORDS,
    analyze_text,
    count_syllables,
    find_unfamiliar_words,
    interpret_spache,
    is_familiar_word,
    spache_from_counts,
    spache_score,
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


def test_unfamiliar_words_not_familiar():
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


def test_find_unfamiliar_words():
    found = find_unfamiliar_words("The cat studied photosynthesis today.")
    assert "photosynthesis" in found
    assert "cat" not in found


def test_spache_from_counts_known_value():
    # 0.141*10 + 0.086*20 + 0.839
    assert spache_from_counts(10, 20) == pytest.approx(3.969)
    assert spache_from_counts(0, 0) == pytest.approx(0.839)


def test_spache_from_counts_validation():
    for bad in [(-1, 10), (10, 101), ("x", 10), (10, float("nan"))]:
        with pytest.raises(ValueError):
            spache_from_counts(*bad)


def test_simple_text_no_unfamiliar_words():
    r = analyze_text(SIMPLE)
    assert r["unfamiliar_word_count"] == 0
    assert r["percent_unfamiliar_words"] == 0.0
    assert r["grade_level"] < 3


def test_complex_scores_higher():
    assert analyze_text(COMPLEX)["grade_level"] > analyze_text(SIMPLE)["grade_level"]
    assert analyze_text(COMPLEX)["percent_unfamiliar_words"] > 50


def test_score_function_matches_analyze():
    assert spache_score(SIMPLE) == pytest.approx(analyze_text(SIMPLE)["grade_level"])


def test_interpret_bands():
    assert "below 1st grade" in interpret_spache(0.5)
    assert "primary school" in interpret_spache(2.5)
    assert "above" in interpret_spache(9)
    with pytest.raises(ValueError):
        interpret_spache("high")


def test_unfamiliar_words_raise_grade():
    plain = analyze_text("The cat and the dog play at home each day.")
    fancy = analyze_text("The photosynthesis and the bureaucracy play at home each day.")
    assert fancy["grade_level"] > plain["grade_level"]


def test_empty_and_invalid_text():
    for bad in ["", "   ", "!!! ???", None, 42]:
        with pytest.raises(ValueError):
            analyze_text(bad)
