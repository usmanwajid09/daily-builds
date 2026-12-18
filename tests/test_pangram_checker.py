"""Tests for pangram_checker."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from pangram_checker.pangram_checker import (
    analyze,
    is_lipogram,
    is_pangram,
    is_perfect_pangram,
    letter_coverage,
    lipogram_violations,
    missing_letters,
    shortest_pangram_window,
)

FOX = "The quick brown fox jumps over the lazy dog"
PERFECT = "Mr. Jock, TV quiz PhD, bags few lynx"


def test_is_pangram():
    assert is_pangram(FOX)
    assert is_pangram("Pack my box with five dozen liquor jugs")
    assert not is_pangram("Hello world")


def test_missing_letters():
    assert missing_letters(FOX) == ""
    assert missing_letters("Hello world") == "abcfgijkmnpqstuvxyz"
    assert missing_letters("abc") == "defghijklmnopqrstuvwxyz"


def test_perfect_pangram():
    assert is_perfect_pangram(PERFECT)
    assert not is_perfect_pangram(FOX)  # repeats letters
    assert not is_perfect_pangram("abcdefghijklmnopqrstuvwxyz a")


def test_letter_coverage():
    assert letter_coverage(FOX) == 1.0
    assert letter_coverage("abc") == pytest.approx(3 / 26)
    assert letter_coverage("aaa") == pytest.approx(1 / 26)


def test_lipogram():
    assert is_lipogram("A cat sat on a mat", "e")
    assert not is_lipogram("The cat", "e")
    assert is_lipogram("A cat", "ez")
    assert not is_lipogram("A cat", "az")


def test_lipogram_violations():
    assert lipogram_violations("Hello there", "e") == 3
    assert lipogram_violations("Hello", "z") == 0


def test_shortest_window_none():
    assert shortest_pangram_window("Hello world") is None


def test_shortest_window_perfect():
    window = shortest_pangram_window(PERFECT)
    assert is_perfect_pangram(window)
    assert len(window) == len(PERFECT)


def test_shortest_window_trims_padding():
    text = "zzz " + "abcdefghijklmnopqrstuvwxyz" + " zzz"
    assert shortest_pangram_window(text) == "abcdefghijklmnopqrstuvwxyz"


def test_shortest_window_in_sentence():
    window = shortest_pangram_window(FOX)
    assert is_pangram(window)
    assert len(window) <= len(FOX)


def test_analyze():
    result = analyze(FOX)
    assert result["is_pangram"] is True
    assert result["distinct_letters"] == 26
    assert result["coverage"] == 1.0
    assert result["missing_letters"] == ""
    assert result["shortest_window_length"] == len(result["shortest_window"])


def test_analyze_non_pangram():
    result = analyze("Hello world")
    assert result["is_pangram"] is False
    assert result["shortest_window"] is None
    assert result["shortest_window_length"] is None


def test_validation():
    with pytest.raises(ValueError):
        is_pangram("")
    with pytest.raises(ValueError):
        is_pangram(None)
    with pytest.raises(ValueError):
        is_lipogram("text", "")
    with pytest.raises(ValueError):
        is_lipogram("text", "e1")
    with pytest.raises(ValueError):
        shortest_pangram_window("   ")
