"""Tests for vowel_harmony_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from vowel_harmony_analyzer.vowel_harmony_analyzer import (
    analyze_text,
    check_harmony,
    classify_vowel,
    extract_vowels,
    harmony_score,
    is_harmonious,
    is_vowel,
    rounded_vowels,
)


def test_classify_back_rounded():
    info = classify_vowel("o")
    assert info["backness"] == "back"
    assert info["rounded"] is True
    assert info["height"] == "mid"


def test_classify_front_unrounded_low():
    info = classify_vowel("ä")
    assert (info["backness"], info["rounded"], info["height"]) == (
        "front", False, "low")


def test_classify_neutral_vowels():
    assert classify_vowel("e")["neutral"] is True
    assert classify_vowel("i")["neutral"] is True
    assert classify_vowel("a")["neutral"] is False


def test_classify_accent_folds():
    assert classify_vowel("É")["vowel"] == "e"


def test_is_vowel():
    assert is_vowel("u") and is_vowel("ö")
    assert not is_vowel("k") and not is_vowel("ß")


def test_extract_vowels():
    assert extract_vowels("talossa") == ["a", "o", "a"]
    assert extract_vowels("krk") == []


def test_back_word_harmonious():
    result = check_harmony("talossa")
    assert result["harmonious"] is True
    assert result["dominant"] == "back"
    assert result["back_count"] == 3


def test_front_word_harmonious():
    result = check_harmony("kylässä")
    assert result["harmonious"] is True
    assert result["dominant"] == "front"


def test_neutral_mixes_with_back():
    # Finnish kirja: neutral i + back a is fine.
    assert is_harmonious("kirja")
    assert check_harmony("kirja")["dominant"] == "back"


def test_neutral_only_word():
    result = check_harmony("evler")
    assert result["dominant"] == "neutral"
    assert result["harmonious"] is True


def test_mixed_word_disharmonious():
    result = check_harmony("käsiätalo")  # ä ... a/o mix
    assert result["harmonious"] is False
    assert result["dominant"] == "mixed"


def test_no_vowels_word():
    result = check_harmony("krk")
    assert result["has_vowels"] is False
    assert result["dominant"] is None
    assert result["harmonious"] is True  # vacuously


def test_rounded_vowels():
    assert rounded_vowels("okul") == ["o", "u"]
    assert rounded_vowels("talo") == ["o"]


def test_harmony_score():
    assert harmony_score("talossa kylässä") == 1.0
    assert harmony_score("talossa käsiätalo") == pytest.approx(0.5)


def test_analyze_text_counts():
    profile = analyze_text("talossa kylässä evler käsiätalo")
    assert profile["word_count"] == 4
    assert profile["harmonious_count"] == 3
    assert profile["disharmonious_words"] == ["käsiätalo"]
    assert profile["front_words"] == 1
    assert profile["back_words"] == 1
    assert profile["neutral_words"] == 1


def test_case_insensitive():
    assert check_harmony("TALOSSA")["harmonious"] is True


def test_invalid_word_raises():
    with pytest.raises(ValueError, match="empty"):
        check_harmony("  ")
    with pytest.raises(ValueError, match="letters only"):
        check_harmony("abc123")


def test_invalid_vowel_raises():
    with pytest.raises(ValueError, match="not a known vowel"):
        classify_vowel("k")
    with pytest.raises(ValueError, match="single character"):
        classify_vowel("ae")


def test_empty_text_raises():
    with pytest.raises(ValueError, match="at least one word"):
        analyze_text("123 !!!")
