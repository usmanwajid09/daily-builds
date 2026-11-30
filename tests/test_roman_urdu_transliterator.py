"""Tests for roman_urdu_transliterator.model (Roman Urdu <-> Urdu)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from roman_urdu_transliterator.model import (
    roman_to_urdu,
    transliterate,
    urdu_to_roman,
)


def test_roman_to_urdu_single_words():
    assert roman_to_urdu("salam") == "سلام"
    assert roman_to_urdu("dost") == "دوست"
    assert roman_to_urdu("shukriya") == "شکریہ"


def test_urdu_to_roman_single_words():
    assert urdu_to_roman("سلام") == "salam"
    assert urdu_to_roman("دوست") == "dost"
    assert urdu_to_roman("شکریہ") == "shukriya"


def test_roman_to_urdu_sentence():
    assert roman_to_urdu("salam dost, kaisa hai tumhara din?") == (
        "سلام دوست، کیسا ہے تمہارا دن؟"
    )


def test_urdu_to_roman_sentence():
    assert urdu_to_roman("سلام دوست، کیسا ہے تمہارا دن؟") == (
        "salam dost, kaisa hai tumhara din?"
    )


def test_round_trip_sentence():
    sentence = "salam dost, kaisa hai tumhara din?"
    assert urdu_to_roman(roman_to_urdu(sentence)) == sentence


def test_unknown_words_pass_through_unchanged():
    assert roman_to_urdu("hello xyzabc") == "hello xyzabc"
    assert urdu_to_roman("hello xyzabc") == "hello xyzabc"


def test_case_insensitive_roman_input():
    assert roman_to_urdu("Salam") == "سلام"
    assert roman_to_urdu("SALAM") == "سلام"


def test_transliterate_dispatches_by_direction():
    assert transliterate("salam", "roman-to-urdu") == "سلام"
    assert transliterate("سلام", "urdu-to-roman") == "salam"


def test_transliterate_rejects_bad_direction():
    with pytest.raises(ValueError):
        transliterate("salam", "english-to-urdu")


def test_empty_text_rejected():
    with pytest.raises(ValueError):
        roman_to_urdu("   ")
    with pytest.raises(ValueError):
        urdu_to_roman("")


def test_non_string_rejected():
    with pytest.raises(TypeError):
        roman_to_urdu(42)
