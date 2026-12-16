"""Tests for automated_readability_index."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from automated_readability_index.automated_readability_index import (
    analyze_text,
    ari_from_counts,
    automated_readability_index,
    count_characters,
    count_syllables,
    interpret_ari,
    split_sentences,
    tokenize_words,
)

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def test_tokenize_and_sentences():
    assert tokenize_words("Hello, world!") == ["Hello", "world"]
    assert len(split_sentences("One. Two! Three?")) == 3
    assert split_sentences("No punctuation here") == ["No punctuation here"]


def test_count_characters_ignores_space_and_punctuation():
    assert count_characters("The cat.") == 6
    assert count_characters("Room 101!") == 7


def test_count_syllables_helper():
    assert count_syllables("cat") == 1
    assert count_syllables("education") == 4
    with pytest.raises(ValueError):
        count_syllables("123")


def test_ari_from_counts_known_value():
    # 34 chars, 12 words, 2 sentences: 4.71*34/12 + 0.5*6 - 21.43
    assert ari_from_counts(34, 12, 2) == pytest.approx(-5.085)


def test_ari_from_counts_validation():
    for bad in [(0, 10, 1), (10, 0, 1), (10, 10, 0), ("x", 10, 1)]:
        with pytest.raises(ValueError):
            ari_from_counts(*bad)


def test_simple_text_grade_one():
    r = analyze_text("The cat sat on the mat. The dog ran in the sun.")
    assert r["words"] == 12
    assert r["sentences"] == 2
    assert r["characters"] == 34
    assert r["grade_level"] == 1
    assert r["age_range"] == "5-6"


def test_complex_scores_higher_than_simple():
    assert analyze_text(COMPLEX)["ari_score"] > analyze_text(SIMPLE)["ari_score"]
    assert analyze_text(COMPLEX)["grade_level"] >= 12


def test_score_function_matches_analyze():
    assert automated_readability_index(SIMPLE) == pytest.approx(
        analyze_text(SIMPLE)["ari_score"])


def test_interpret_rounds_up():
    assert interpret_ari(8.0)["grade_level"] == 8
    assert interpret_ari(8.1)["grade_level"] == 9
    assert interpret_ari(8.1)["age_range"] == "13-14"


def test_interpret_clamps_to_table():
    assert interpret_ari(-5)["grade_level"] == 1
    assert interpret_ari(99)["grade_level"] == 14
    assert interpret_ari(99)["reading_level"] == "Professor"


def test_interpret_validation():
    with pytest.raises(ValueError):
        interpret_ari("high")
    with pytest.raises(ValueError):
        interpret_ari(float("inf"))


def test_longer_words_raise_score():
    short = analyze_text("We go to school. We play with friends.")
    long = analyze_text("We go to university. We play with acquaintances.")
    assert long["ari_score"] > short["ari_score"]


def test_longer_sentences_raise_score():
    short = analyze_text("The cat sat. The dog ran. The bird flew.")
    long = analyze_text("The cat sat and the dog ran and the bird flew.")
    assert long["ari_score"] > short["ari_score"]


def test_empty_and_invalid_text():
    for bad in ["", "   ", "!!! ???", None, 42]:
        with pytest.raises(ValueError):
            analyze_text(bad)


def test_averages_reported():
    r = analyze_text(SIMPLE)
    assert r["avg_chars_per_word"] == pytest.approx(
        r["characters"] / r["words"])
    assert r["avg_sentence_length"] == pytest.approx(
        r["words"] / r["sentences"])
