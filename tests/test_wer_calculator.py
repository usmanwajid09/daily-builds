"""Tests for wer_calculator.wer."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from wer_calculator.wer import alignment, error_counts, wer, wer_details


def test_identical_is_zero():
    assert wer("the cat sat", "the cat sat") == 0.0


def test_one_substitution_in_four():
    assert wer("the cat sat down", "the dog sat down") == pytest.approx(0.25)
    assert error_counts("the cat sat down", "the dog sat down") == {
        "substitutions": 1, "deletions": 0, "insertions": 0}


def test_one_deletion():
    assert wer("a b c", "a c") == pytest.approx(1 / 3)
    assert error_counts("a b c", "a c")["deletions"] == 1


def test_one_insertion():
    assert wer("a b c", "a x b c") == pytest.approx(1 / 3)
    assert error_counts("a b c", "a x b c")["insertions"] == 1


def test_empty_hypothesis_is_one():
    assert wer("a b c", "") == 1.0
    assert error_counts("a b c", "")["deletions"] == 3


def test_empty_reference_raises():
    with pytest.raises(ValueError):
        wer("", "a b")
    with pytest.raises(ValueError):
        alignment("  ", "a")


def test_wer_can_exceed_one():
    assert wer("a", "a b c") == pytest.approx(2.0)


def test_mixed_errors():
    # 1 substitution + 1 deletion over 4 reference words.
    assert wer("a b c d", "a x c") == pytest.approx(0.5)
    assert error_counts("a b c d", "a x c") == {
        "substitutions": 1, "deletions": 1, "insertions": 0}


def test_alignment_exact_ops():
    assert alignment("a b c", "a x c d") == [
        ("match", "a", "a"),
        ("substitution", "b", "x"),
        ("match", "c", "c"),
        ("insertion", None, "d"),
    ]


def test_alignment_deletion_tuple():
    assert alignment("a b", "a") == [
        ("match", "a", "a"), ("deletion", "b", None)]


def test_swapped_words_are_two_substitutions():
    assert wer("a b", "b a") == pytest.approx(1.0)
    assert error_counts("a b", "b a")["substitutions"] == 2


def test_case_sensitive():
    assert wer("Cat sat", "cat sat") == pytest.approx(0.5)


def test_token_list_input():
    assert wer(["a", "b"], ["a", "x"]) == pytest.approx(0.5)


def test_details_fields():
    d = wer_details("a b c d", "a x c")
    assert d["wer"] == pytest.approx(0.5)
    assert d["errors"] == 2
    assert d["reference_length"] == 4


def test_non_string_token_raises():
    with pytest.raises(TypeError):
        wer(["a", 3], ["a"])
