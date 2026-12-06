"""Tests for stemmer_lancaster (Lancaster / Paice stemmer, 1990).

Expected stems are the classic Lancaster outputs: aggressive stems
such as "living" -> "liv", "relational" -> "relat", "maximum" ->
"maxim", "provision" -> "provid", "generalization" -> "gener".
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from stemmer_lancaster import LancasterStemmer, stem, stem_text

KNOWN = [
    ("caresses", "caress"),
    ("ponies", "poni"),
    ("running", "run"),
    ("hopping", "hop"),
    ("living", "liv"),
    ("lively", "liv"),
    ("relational", "relat"),
    ("maximum", "maxim"),
    ("presumably", "presum"),
    ("provision", "provid"),
    ("generalization", "gener"),
    ("happiness", "happi"),
    ("connected", "connect"),
    ("connecting", "connect"),
    ("connection", "connect"),
    ("connections", "connect"),
    ("workers", "work"),
    ("class", "class"),
    ("boss", "boss"),
    ("happy", "happi"),
    ("create", "creat"),
    ("teacher", "teach"),
]


@pytest.mark.parametrize("word,expected", KNOWN)
def test_known_stems(word, expected):
    assert stem(word) == expected


def test_living_and_lively_collapse():
    assert stem("living") == stem("lively") == "liv"


def test_connection_family_collapses():
    stems = {stem(w) for w in ("connected", "connecting", "connection")}
    assert stems == {"connect"}


def test_more_aggressive_than_porter():
    # Porter keeps "relational" as "relat" too, but Lancaster goes
    # further on -ization words: Porter gives "gener", Lancaster
    # also "gener" -- the clear split is "maximum": Porter "maximum",
    # Lancaster "maxim".
    assert stem("maximum") == "maxim"
    assert stem("provision") == "provid"


def test_uppercase_input_is_lowercased():
    assert stem("RUNNING") == "run"


def test_stem_text_stems_words_only():
    out = stem_text("The living dogs are running!")
    assert out == "the liv dog ar run!"


def test_empty_word_raises():
    with pytest.raises(ValueError, match="must not be empty"):
        stem("")


def test_non_string_raises():
    with pytest.raises(TypeError, match="must be a string"):
        stem(42)


def test_non_alpha_raises():
    with pytest.raises(ValueError, match="letters only"):
        stem("hello2")


def test_stem_text_non_string_raises():
    with pytest.raises(TypeError, match="must be a string"):
        stem_text(None)


def test_short_word_survives():
    assert stem("a") == "a"
    assert stem("be") == "be"


def test_class_instance_matches_function():
    assert LancasterStemmer().stem("running") == "run"
