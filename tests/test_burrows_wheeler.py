"""Tests for burrows_wheeler."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from burrows_wheeler.burrows_wheeler import (
    analyze,
    bwt,
    count_runs,
    inverse_bwt,
    rotations,
)


def test_banana():
    assert bwt("banana") == "annb$aa"
    assert inverse_bwt("annb$aa") == "banana"


def test_single_character():
    assert bwt("a") == "a$"
    assert inverse_bwt("a$") == "a"


def test_round_trip_various():
    for text in ["mississippi", "hello world", "aaaaaa", "abcabcabc",
                 "the quick brown fox", "zyx", "a"]:
        assert inverse_bwt(bwt(text)) == text


def test_transformed_is_permutation_plus_sentinel():
    text = "mississippi"
    assert sorted(bwt(text)) == sorted(text + "$")


def test_rotations_sorted_and_complete():
    rows = rotations("banana")
    assert rows == sorted(rows)
    assert len(rows) == 7
    assert "banana$" in rows


def test_custom_sentinel():
    assert bwt("banana", sentinel="#") == "annb#aa"
    assert inverse_bwt("annb#aa", sentinel="#") == "banana"
    # '$' is then an ordinary character
    assert inverse_bwt(bwt("a$b", sentinel="#"), sentinel="#") == "a$b"


def test_count_runs():
    assert count_runs("aaabbb") == 2
    assert count_runs("abc") == 3
    assert count_runs("a") == 1
    assert count_runs("annb$aa") == 5


def test_analyze():
    result = analyze("banana")
    assert result["transformed"] == "annb$aa"
    assert result["round_trip_ok"] is True
    assert result["runs_before"] == 6
    assert result["runs_after"] == 5


def test_repetitive_text_clusters():
    result = analyze("abcabcabcabc")
    assert result["runs_after"] < result["runs_before"]
    assert result["round_trip_ok"] is True


def test_unicode_round_trip():
    text = "héllo wörld héllo"
    assert inverse_bwt(bwt(text)) == text


def test_spaces_and_punctuation():
    text = "to be, or not to be!"
    assert inverse_bwt(bwt(text)) == text


def test_validation_empty_and_type():
    with pytest.raises(ValueError):
        bwt("")
    with pytest.raises(ValueError):
        bwt(None)
    with pytest.raises(ValueError):
        inverse_bwt("")
    with pytest.raises(ValueError):
        count_runs("")


def test_validation_sentinel():
    with pytest.raises(ValueError):
        bwt("has $ inside")
    with pytest.raises(ValueError):
        bwt("banana", sentinel="$$")
    with pytest.raises(ValueError):
        bwt("banana", sentinel="")
    with pytest.raises(ValueError):
        inverse_bwt("annbaaa")      # no sentinel
    with pytest.raises(ValueError):
        inverse_bwt("annb$aa$")     # two sentinels
