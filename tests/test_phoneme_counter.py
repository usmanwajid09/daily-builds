"""Tests for phoneme_counter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from phoneme_counter.phoneme_counter import (
    analyze_text,
    analyze_word,
    compare_words,
    count_phonemes,
    grapheme_to_phonemes,
    phoneme_frequency,
)


def test_sh_digraph():
    assert grapheme_to_phonemes("ship") == ["SH", "IH", "P"]


def test_ph_and_silent_e():
    assert grapheme_to_phonemes("phone") == ["F", "AA", "N"]


def test_ch_and_ee():
    assert grapheme_to_phonemes("cheese") == ["CH", "IY", "S"]


def test_igh_trigraph():
    assert grapheme_to_phonemes("night") == ["N", "AY", "T"]


def test_qu_two_phonemes():
    assert grapheme_to_phonemes("queen") == ["K", "W", "IY", "N"]


def test_soft_c_and_final_y():
    assert grapheme_to_phonemes("city") == ["S", "IH", "T", "IY"]


def test_hard_c_and_g():
    assert grapheme_to_phonemes("cat") == ["K", "AE", "T"]
    assert grapheme_to_phonemes("go") == ["G", "AA"]


def test_soft_g():
    assert grapheme_to_phonemes("gem") == ["JH", "EH", "M"]


def test_x_splits():
    assert grapheme_to_phonemes("box") == ["B", "AA", "K", "S"]


def test_ng_and_th():
    assert grapheme_to_phonemes("thing") == ["TH", "IH", "NG"]


def test_initial_y_glide():
    assert grapheme_to_phonemes("yes")[0] == "Y"


def test_r_coloured_vowel():
    assert grapheme_to_phonemes("her") == ["HH", "ER"]


def test_count_phonemes():
    counts = count_phonemes("the cat")
    assert counts == {"TH": 1, "EH": 1, "K": 1, "AE": 1, "T": 1}


def test_phoneme_frequency_sorted():
    freq = phoneme_frequency("banana")
    assert freq[0] == ("AE", 3)
    assert dict(freq)["N"] == 2


def test_analyze_word():
    profile = analyze_word("ship")
    assert profile["phoneme_count"] == 3
    assert profile["vowel_phonemes"] == ["IH"]
    assert profile["syllable_estimate"] == 1
    assert profile["consonant_phonemes"] == ["SH", "P"]


def test_analyze_text():
    stats = analyze_text("the cat sat")
    assert stats["word_count"] == 3
    assert stats["total_phonemes"] == 8
    assert stats["most_common_phoneme"] == ("AE", 2)
    assert 0.0 < stats["vowel_phoneme_fraction"] < 1.0


def test_compare_words():
    result = compare_words("ship", "chip")
    assert result["shared"] == ["IH", "P"]
    assert result["only_a"] == ["SH"]
    assert result["only_b"] == ["CH"]
    assert result["jaccard"] == pytest.approx(0.5)
    assert result["same_phonemes"] is False


def test_compare_identical_words():
    result = compare_words("cat", "cat")
    assert result["jaccard"] == 1.0
    assert result["same_phonemes"] is True


def test_case_insensitive():
    assert grapheme_to_phonemes("SHIP") == ["SH", "IH", "P"]


def test_invalid_word_raises():
    with pytest.raises(ValueError, match="empty"):
        grapheme_to_phonemes("")
    with pytest.raises(ValueError, match="letters only"):
        grapheme_to_phonemes("abc123")
    with pytest.raises(ValueError, match="must be a string"):
        grapheme_to_phonemes(None)


def test_empty_text_raises():
    with pytest.raises(ValueError, match="at least one word"):
        count_phonemes("123 !!!")
