"""Tests for gunning_fog_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import pytest

from gunning_fog_analyzer.gunning_fog_analyzer import (
    analyze_text,
    count_syllables,
    find_complex_words,
    gunning_fog_index,
    interpret_fog,
    is_complex_word,
)

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def test_syllable_counter():
    assert count_syllables("cat") == 1
    assert count_syllables("hello") == 2
    assert count_syllables("education") == 4
    assert count_syllables("university") == 5
    with pytest.raises(ValueError):
        count_syllables("")


def test_is_complex_word_basic():
    assert is_complex_word("education") is True
    assert is_complex_word("beautiful") is True
    assert is_complex_word("cat") is False
    assert is_complex_word("hello") is False


def test_proper_noun_excluded_mid_sentence():
    assert is_complex_word("Alexander", sentence_start=False) is False
    assert find_complex_words("We met Alexander today.") == []


def test_capitalised_word_at_sentence_start_counts():
    assert is_complex_word("Alexander", sentence_start=True) is True


def test_ed_es_exclusions():
    # Only reach 3 syllables via the -ed / -es ending.
    assert count_syllables("completed") == 3
    assert is_complex_word("completed") is False
    assert is_complex_word("increases") is False


def test_is_complex_word_invalid():
    with pytest.raises(ValueError):
        is_complex_word("")
    with pytest.raises(ValueError):
        is_complex_word(None)


def test_find_complex_words_order_and_duplicates():
    found = find_complex_words("Education matters. Education helps everyone.")
    assert found.count("Education") == 2


def test_simple_text_low_fog():
    r = analyze_text(SIMPLE)
    assert r["complex_word_count"] == 0
    assert r["fog_index"] < 6
    assert r["interpretation"].startswith("very easy")


def test_complex_text_high_fog():
    r = analyze_text(COMPLEX)
    assert r["fog_index"] > analyze_text(SIMPLE)["fog_index"]
    assert r["fog_index"] > 12
    assert r["percent_complex_words"] > 20


def test_formula_recomputes_from_counts():
    r = analyze_text(COMPLEX)
    expected = 0.4 * (r["words"] / r["sentences"]
                      + 100 * r["complex_word_count"] / r["words"])
    assert r["fog_index"] == pytest.approx(expected)
    assert r["percent_complex_words"] == pytest.approx(
        100 * r["complex_word_count"] / r["words"])


def test_counts():
    r = analyze_text("The cat sat. Education is important.")
    assert r["words"] == 6
    assert r["sentences"] == 2
    assert "Education" in r["complex_words"]


def test_interpret_bands():
    assert interpret_fog(5).startswith("very easy")
    assert interpret_fog(7).startswith("easy")
    assert interpret_fog(10).startswith("fairly difficult")
    assert interpret_fog(13).startswith("difficult")
    assert interpret_fog(16).startswith("very difficult")
    assert interpret_fog(19).startswith("extremely difficult")


def test_empty_and_wordless_raise():
    for bad in ["", "   ", "123 !!!"]:
        with pytest.raises(ValueError):
            analyze_text(bad)


def test_non_string_and_invalid_score_raise():
    with pytest.raises(ValueError):
        analyze_text(None)
    with pytest.raises(ValueError):
        interpret_fog(math.nan)


def test_convenience_function_matches():
    assert gunning_fog_index(COMPLEX) == analyze_text(COMPLEX)["fog_index"]
