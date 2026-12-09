"""Tests for snowball_stemmer.snowball (Porter2)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from snowball_stemmer.snowball import SnowballStemmer, stem, stem_text


def test_step1a_plurals():
    assert stem("caresses") == "caress"
    assert stem("ponies") == "poni"
    assert stem("ties") == "tie"
    assert stem("caress") == "caress"
    assert stem("cats") == "cat"


def test_step1b_ed_ing():
    assert stem("agreed") == "agre"
    assert stem("plastered") == "plaster"
    assert stem("motoring") == "motor"
    assert stem("sing") == "sing"
    assert stem("feed") == "feed"


def test_step1b_double_and_short():
    assert stem("hopping") == "hop"
    assert stem("tanned") == "tan"
    assert stem("falling") == "fall"
    assert stem("filing") == "file"
    assert stem("sized") == "size"


def test_step1c_y_to_i():
    assert stem("happy") == "happi"
    assert stem("sky") == "sky"
    assert stem("cry") == "cri"


def test_step2_derivational():
    assert stem("relational") == "relat"
    assert stem("conditional") == "condit"
    assert stem("vietnamization") == "vietnam"
    assert stem("hopefulness") == "hope"
    assert stem("sensibiliti") == "sensibl"


def test_step3():
    assert stem("triplicate") == "triplic"
    assert stem("formalize") == "formal"
    assert stem("hopeful") == "hope"
    assert stem("goodness") == "good"


def test_step4():
    assert stem("revival") == "reviv"
    assert stem("allowance") == "allow"
    assert stem("adjustable") == "adjust"
    assert stem("adoption") == "adopt"
    assert stem("effective") == "effect"


def test_step5_final_e_and_ll():
    assert stem("probate") == "probat"
    assert stem("rate") == "rate"
    assert stem("cease") == "ceas"
    assert stem("controll") == "control"
    assert stem("roll") == "roll"


def test_exceptions():
    assert stem("skies") == "sky"
    assert stem("dying") == "die"
    assert stem("early") == "earli"
    assert stem("news") == "news"
    assert stem("atlas") == "atlas"


def test_invariants():
    assert stem("inning") == "inning"
    assert stem("proceed") == "proceed"
    assert stem("herring") == "herring"


def test_possessive_step0():
    assert stem("cat's") == "cat"
    assert stem("cats'") == "cat"


def test_case_and_short_words():
    assert stem("Running") == "run"
    assert stem("by") == "by"
    assert stem("a") == "a"


def test_stem_text():
    assert stem_text("The cats were running.") == "the cat were run"


def test_class_api_reusable():
    s = SnowballStemmer()
    assert s.stem("ponies") == s.stem("ponies") == "poni"


def test_invalid_input():
    with pytest.raises(TypeError):
        stem(42)
    with pytest.raises(ValueError):
        stem("   ")
    with pytest.raises(ValueError):
        stem("hello123")
    with pytest.raises(TypeError):
        stem_text(None)
