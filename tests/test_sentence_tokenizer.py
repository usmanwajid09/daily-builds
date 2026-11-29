"""Tests for sentence_tokenizer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from sentence_tokenizer import SentenceTokenizer, tokenize, tokenize_with_spans


def test_simple_two_sentences():
    assert tokenize("Hello world. How are you?") == ["Hello world.", "How are you?"]


def test_single_sentence_no_terminator():
    assert tokenize("Just one sentence") == ["Just one sentence"]


def test_abbreviation_dr_and_mr():
    assert tokenize("Dr. Smith met Mr. Jones today. They talked.") == [
        "Dr. Smith met Mr. Jones today.",
        "They talked.",
    ]


def test_abbreviation_eg_and_ie():
    result = tokenize("Bring fruit, e.g. apples and pears. That is, i.e. the red ones.")
    assert len(result) == 2
    assert result[0] == "Bring fruit, e.g. apples and pears."
    assert result[1] == "That is, i.e. the red ones."


def test_decimal_numbers_not_split():
    assert tokenize("The price is 12.50 dollars. It rose 3.45 percent.") == [
        "The price is 12.50 dollars.",
        "It rose 3.45 percent.",
    ]


def test_initialism_usa():
    assert tokenize("The U.S.A. team won. Everyone cheered.") == [
        "The U.S.A. team won.",
        "Everyone cheered.",
    ]


def test_ellipsis_mid_sentence():
    assert tokenize("Wait... did you see that? Yes, I did.") == [
        "Wait... did you see that?",
        "Yes, I did.",
    ]


def test_question_and_exclamation():
    assert tokenize("Really? Yes! No way!") == ["Really?", "Yes!", "No way!"]


def test_quoted_speech():
    result = tokenize('He said, "Meet me at noon." Then he left.')
    assert result == ['He said, "Meet me at noon."', "Then he left."]


def test_month_abbreviation():
    assert tokenize("We met on Jan. 5. It was cold.") == [
        "We met on Jan. 5.",
        "It was cold.",
    ]


def test_am_pm_times():
    assert tokenize("The meeting is at 9.30 a.m. sharp. Do not be late.") == [
        "The meeting is at 9.30 a.m. sharp.",
        "Do not be late.",
    ]


def test_spans_slice_back():
    text = "Dr. Smith arrived. He left at 3.45 p.m.!"
    for sentence, start, end in tokenize_with_spans(text):
        assert text[start:end] == sentence
    assert [s for s, _, _ in tokenize_with_spans(text)] == tokenize(text)


def test_span_offsets_are_correct():
    text = "First sentence. Second one here."
    spans = tokenize_with_spans(text)
    assert spans == [("First sentence.", 0, 15), ("Second one here.", 16, 32)]


def test_empty_string_raises():
    with pytest.raises(ValueError):
        tokenize("")
    with pytest.raises(ValueError):
        tokenize("   ")


def test_non_string_raises():
    with pytest.raises(TypeError):
        tokenize(42)
    with pytest.raises(TypeError):
        tokenize(None)


def test_class_and_function_agree():
    text = "One. Two? Three!"
    assert SentenceTokenizer().tokenize(text) == tokenize(text)
