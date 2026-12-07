"""Tests for coreference_simple."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from coreference_simple import resolve_coreference


def pairs(text):
    return [(m.pronoun.lower(), m.antecedent) for m in resolve_coreference(text)]


def test_female_pronoun_to_female_name():
    assert pairs("Mary arrived early. She smiled.") == [("she", "Mary")]


def test_male_pronoun_to_male_name():
    assert pairs("John arrived early. He smiled.") == [("he", "John")]


def test_neuter_pronoun_to_noun():
    assert pairs("Mary picked up the book. She opened it.") == [
        ("she", "Mary"), ("it", "book")]


def test_plural_pronoun_to_plural_noun():
    result = pairs("The students finished their project. They celebrated.")
    assert ("they", "students") in result


def test_gender_filter_beats_recency():
    # Bob is more recent, but 'she' must still go to Alice.
    assert pairs("Alice met Bob. She waved.") == [("she", "Alice")]


def test_object_pronoun():
    result = pairs("John saw Mary and he smiled at her.")
    assert ("he", "John") in result and ("her", "Mary") in result


def test_no_antecedent_returns_none():
    mentions = resolve_coreference("She left early.")
    assert mentions[0].antecedent is None and mentions[0].score == 0.0


def test_no_pronouns_returns_empty():
    assert resolve_coreference("Mary read the book.") == []


def test_unknown_capitalized_name():
    assert pairs("John met Zara. She smiled.") == [("she", "Zara")]


def test_sentence_index_recorded():
    mentions = resolve_coreference("Mary left. She went home. She slept.")
    assert [m.sentence_index for m in mentions] == [1, 2]


def test_possessive_pronouns():
    result = pairs("Alice lost her key. Bob found his book.")
    assert ("her", "Alice") in result and ("his", "Bob") in result


def test_validation_errors():
    with pytest.raises(ValueError):
        resolve_coreference("   ")
    with pytest.raises(TypeError):
        resolve_coreference(None)
    with pytest.raises(TypeError):
        resolve_coreference(42)
