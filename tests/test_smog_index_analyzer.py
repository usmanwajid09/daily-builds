"""Tests for smog_index_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math

import pytest

from smog_index_analyzer.smog_index_analyzer import (
    analyze_text,
    count_polysyllables,
    count_syllables,
    find_polysyllables,
    interpret_smog,
    smog_index,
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
    assert count_syllables("beautiful") == 3
    assert count_syllables("university") == 5
    with pytest.raises(ValueError):
        count_syllables("42")


def test_find_polysyllables():
    found = find_polysyllables("Education and beautiful music help.")
    assert "Education" in found
    assert "beautiful" in found
    assert "music" not in found


def test_count_polysyllables():
    assert count_polysyllables(SIMPLE) == 0
    assert count_polysyllables(COMPLEX) > 10
    assert count_polysyllables(COMPLEX) == len(find_polysyllables(COMPLEX))


def test_simple_text_minimum_smog():
    r = analyze_text(SIMPLE)
    assert r["polysyllable_count"] == 0
    assert r["smog_index"] == pytest.approx(3.1291)


def test_complex_text_high_smog():
    r = analyze_text(COMPLEX)
    assert r["smog_index"] > analyze_text(SIMPLE)["smog_index"]
    assert r["smog_index"] > 12


def test_formula_recomputes_from_counts():
    r = analyze_text(COMPLEX)
    expected = 1.043 * math.sqrt(r["polysyllable_count"] * 30 / r["sentences"]) + 3.1291
    assert r["smog_index"] == pytest.approx(expected)


def test_short_text_warns():
    r = analyze_text(SIMPLE)
    assert r["sentences"] < 30
    assert r["reliable"] is False
    assert r["warning"] is not None
    assert "30" in r["warning"]


def test_thirty_sentences_reliable_no_warning():
    text = " ".join(["The cat sat on the mat."] * 30)
    r = analyze_text(text)
    assert r["sentences"] == 30
    assert r["reliable"] is True
    assert r["warning"] is None


def test_more_polysyllables_raise_smog():
    few = analyze_text("Education helps. The cat sat. The dog ran.")
    many = analyze_text("Education university readability. The cat sat. The dog ran.")
    assert many["smog_index"] > few["smog_index"]


def test_counts():
    r = analyze_text("The cat sat. The dog ran fast!")
    assert r["words"] == 7
    assert r["sentences"] == 2


def test_interpret_bands():
    assert interpret_smog(5).startswith("very easy")
    assert interpret_smog(7).startswith("easy")
    assert interpret_smog(10).startswith("fairly difficult")
    assert interpret_smog(13).startswith("difficult")
    assert interpret_smog(16).startswith("very difficult")
    assert interpret_smog(19).startswith("extremely difficult")


def test_empty_and_wordless_raise():
    for bad in ["", "   ", "123 !!!"]:
        with pytest.raises(ValueError):
            analyze_text(bad)


def test_non_string_raises():
    with pytest.raises(ValueError):
        analyze_text(None)
    with pytest.raises(ValueError):
        count_polysyllables(7)


def test_invalid_score_raises():
    with pytest.raises(ValueError):
        interpret_smog("high")
    with pytest.raises(ValueError):
        interpret_smog(math.inf)


def test_convenience_function_matches():
    assert smog_index(COMPLEX) == analyze_text(COMPLEX)["smog_index"]
