"""Tests for lemmatizer_simple.lemmatizer (rule-based lemmatizer)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from lemmatizer_simple.lemmatizer import lemmatize, lemmatize_sentence


def test_irregular_plurals():
    assert lemmatize("children") == "child"
    assert lemmatize("men") == "man"
    assert lemmatize("women") == "woman"
    assert lemmatize("feet") == "foot"
    assert lemmatize("teeth") == "tooth"
    assert lemmatize("mice") == "mouse"
    assert lemmatize("people") == "person"


def test_irregular_verbs():
    assert lemmatize("went") == "go"
    assert lemmatize("was") == "be"
    assert lemmatize("were") == "be"
    assert lemmatize("has") == "have"
    assert lemmatize("did") == "do"


def test_irregular_comparatives():
    assert lemmatize("better") == "good"
    assert lemmatize("best") == "good"
    assert lemmatize("worse") == "bad"


def test_ies_to_y():
    assert lemmatize("stories") == "story"
    assert lemmatize("flies") == "fly"
    assert lemmatize("studies") == "study"
    assert lemmatize("tries") == "try"


def test_es_after_sibilants():
    assert lemmatize("watches") == "watch"
    assert lemmatize("dishes") == "dish"
    assert lemmatize("boxes") == "box"
    assert lemmatize("buses") == "bus"
    assert lemmatize("goes") == "go"


def test_plain_plural_s():
    assert lemmatize("dogs") == "dog"
    assert lemmatize("cats") == "cat"
    assert lemmatize("books") == "book"


def test_ing_forms():
    assert lemmatize("running") == "run"
    assert lemmatize("swimming") == "swim"
    assert lemmatize("walking") == "walk"
    assert lemmatize("studying") == "study"
    assert lemmatize("trying") == "try"


def test_ing_silent_e_restored():
    assert lemmatize("making") == "make"
    assert lemmatize("taking") == "take"
    assert lemmatize("writing") == "write"
    assert lemmatize("coming") == "come"


def test_ed_forms():
    assert lemmatize("walked") == "walk"
    assert lemmatize("stopped") == "stop"
    assert lemmatize("dropped") == "drop"
    assert lemmatize("studied") == "study"
    assert lemmatize("tried") == "try"
    assert lemmatize("liked") == "like"
    assert lemmatize("played") == "play"


def test_do_not_strip_words():
    assert lemmatize("bus") == "bus"
    assert lemmatize("this") == "this"
    assert lemmatize("series") == "series"
    assert lemmatize("status") == "status"
    assert lemmatize("gas") == "gas"


def test_already_lemma_unchanged():
    assert lemmatize("dog") == "dog"
    assert lemmatize("run") == "run"
    assert lemmatize("happy") == "happy"


def test_case_insensitive():
    assert lemmatize("Children") == "child"
    assert lemmatize("RUNNING") == "run"


def test_lemmatize_sentence():
    assert lemmatize_sentence("The children were running.") == \
        "the child be run."
    assert lemmatize_sentence("Dogs chased cats!") == "dog chase cat!"


def test_empty_word_raises():
    with pytest.raises(ValueError):
        lemmatize("")
    with pytest.raises(ValueError):
        lemmatize("   ")


def test_non_letter_word_raises():
    with pytest.raises(ValueError):
        lemmatize("123")
    with pytest.raises(ValueError):
        lemmatize("don't")


def test_non_string_raises():
    with pytest.raises(TypeError):
        lemmatize(42)
    with pytest.raises(TypeError):
        lemmatize_sentence(None)


def test_empty_sentence_raises():
    with pytest.raises(ValueError):
        lemmatize_sentence("   ")
