"""Tests for jaro_winkler_similarity.jaro_winkler."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from jaro_winkler_similarity.jaro_winkler import (
    best_match, jaro, jaro_distance, jaro_winkler, jaro_winkler_distance)


def test_martha_classic_values():
    assert jaro("MARTHA", "MARHTA") == pytest.approx(0.944444, abs=1e-6)
    assert jaro_winkler("MARTHA", "MARHTA") == pytest.approx(0.961111, abs=1e-6)


def test_dwayne_classic_values():
    assert jaro("DWAYNE", "DUANE") == pytest.approx(0.822222, abs=1e-6)
    assert jaro_winkler("DWAYNE", "DUANE") == pytest.approx(0.84, abs=1e-6)


def test_dixon_classic_values():
    assert jaro("DIXON", "DICKSONX") == pytest.approx(0.766667, abs=1e-6)
    assert jaro_winkler("DIXON", "DICKSONX") == pytest.approx(0.813333, abs=1e-6)


def test_identical_and_empty():
    assert jaro("abc", "abc") == 1.0
    assert jaro_winkler("abc", "abc") == 1.0
    assert jaro("", "") == 1.0
    assert jaro("abc", "") == 0.0
    assert jaro("", "abc") == 0.0


def test_no_common_characters():
    assert jaro("abc", "xyz") == 0.0
    assert jaro("a", "b") == 0.0
    assert jaro("a", "a") == 1.0


def test_case_sensitive():
    assert jaro("A", "a") == 0.0


def test_symmetry():
    for a, b in [("MARTHA", "MARHTA"), ("lahore", "karachi"),
                 ("python", "pythons")]:
        assert jaro(a, b) == pytest.approx(jaro(b, a))


def test_no_boost_below_threshold():
    score = jaro("lahore", "karachi")
    assert score < 0.7
    assert jaro_winkler("lahore", "karachi") == pytest.approx(score)


def test_prefix_capped_at_four():
    # Jaro = (7/8 + 7/8 + 1)/3; boost uses prefix 4, not 7.
    assert jaro("abcdefgh", "abcdefgx") == pytest.approx(0.916667, abs=1e-6)
    assert jaro_winkler("abcdefgh", "abcdefgx") == pytest.approx(0.95)


def test_distances_are_complements():
    assert jaro_distance("MARTHA", "MARHTA") == pytest.approx(
        1 - 0.944444, abs=1e-6)
    assert jaro_winkler_distance("MARTHA", "MARHTA") == pytest.approx(
        1 - 0.961111, abs=1e-6)
    assert jaro_distance("abc", "abc") == 0.0


def test_best_match_picks_closest():
    match, score = best_match(
        "Usman Wajd", ["Usman Ahmed", "Usman Wajid", "Fatima Noor"])
    assert match == "Usman Wajid"
    assert score > 0.95


def test_best_match_threshold_returns_none():
    assert best_match("zzzz", ["apple", "banana"], threshold=0.9) is None


def test_best_match_tie_first_wins():
    match, _ = best_match("abz", ["abx", "aby"])
    assert match == "abx"


def test_best_match_validation():
    with pytest.raises(ValueError):
        best_match("", ["abc"])
    with pytest.raises(ValueError):
        best_match("abc", [])
    with pytest.raises(TypeError):
        best_match("abc", "abc")
    with pytest.raises(ValueError):
        best_match("abc", ["abc"], threshold=1.5)


def test_parameter_validation():
    with pytest.raises(ValueError):
        jaro_winkler("abc", "abd", prefix_weight=0.3)
    with pytest.raises(ValueError):
        jaro_winkler("abc", "abd", boost_threshold=1.2)
    with pytest.raises(ValueError):
        jaro_winkler("abc", "abd", max_prefix=-1)
    with pytest.raises(TypeError):
        jaro(3, "abc")
