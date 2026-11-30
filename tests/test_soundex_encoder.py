"""Tests for soundex_encoder.model (Soundex codes and matching)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from soundex_encoder.model import encode, find_matches, soundex_match


def test_known_codes():
    assert encode("Robert") == "R163"
    assert encode("Rupert") == "R163"
    assert encode("Smith") == "S530"
    assert encode("Smyth") == "S530"
    assert encode("Ashcraft") == "A261"
    assert encode("Tymczak") == "T522"


def test_single_letter_pads_with_zeros():
    assert encode("A") == "A000"


def test_case_insensitive():
    assert encode("robert") == encode("Robert") == encode("ROBERT")


def test_adjacent_equal_codes_collapse():
    # "B" and "P" both map to 1, so "Bobby" collapses to one 1.
    assert encode("Bobby") == "B100"


def test_vowel_breaks_code_run():
    # In "Bab", the vowel separates the two B codes.
    assert encode("Bab") == "B100"
    # In "Bb", there is no vowel, so the second B collapses.
    assert encode("Bb") == "B000"


def test_soundex_match_same_sound():
    assert soundex_match("Smith", "Smyth")
    assert soundex_match("Robert", "Rupert")


def test_soundex_match_different_sound():
    assert not soundex_match("Smith", "Johnson")


def test_find_matches_returns_sound_alikes():
    matches = find_matches(
        "Robert", ["Robert", "Rupert", "Roberto", "Alice", "Smith"]
    )
    assert [name for name, _ in matches] == ["Robert", "Rupert", "Roberto"]


def test_find_matches_empty_when_none_sound_alike():
    assert find_matches("Smith", ["Alice", "Johnson"]) == []


def test_encode_rejects_empty_name():
    with pytest.raises(ValueError):
        encode("   ")


def test_encode_rejects_digits():
    with pytest.raises(ValueError):
        encode("R0bert")


def test_encode_rejects_non_string():
    with pytest.raises(TypeError):
        encode(123)


def test_find_matches_rejects_empty_candidates():
    with pytest.raises(ValueError):
        find_matches("Smith", [])
