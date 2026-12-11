"""Tests for qgram_similarity.qgram_similarity."""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from qgram_similarity.qgram_similarity import (
    most_similar, qgram_distance, qgram_profile, qgram_similarity,
)


def test_profile_padded_bigrams():
    assert qgram_profile("abc", q=2) == Counter(
        {"#a": 1, "ab": 1, "bc": 1, "c#": 1})


def test_profile_unpadded():
    assert qgram_profile("abc", q=2, pad=False) == Counter({"ab": 1, "bc": 1})
    assert qgram_profile("ab", q=3, pad=False) == Counter()


def test_profile_trigrams_padded():
    profile = qgram_profile("ab", q=3)
    assert profile == Counter({"##a": 1, "#ab": 1, "ab#": 1, "b##": 1})


def test_profile_counts_multiplicity():
    assert qgram_profile("aaa", q=2, pad=False) == Counter({"aa": 2})
    assert qgram_profile("banana", q=2, pad=False)["an"] == 2


def test_profile_q1_and_custom_pad():
    assert qgram_profile("aab", q=1) == Counter({"a": 2, "b": 1})
    assert qgram_profile("ab", q=2, pad_char="$") == Counter(
        {"$a": 1, "ab": 1, "b$": 1})


def test_identical_similarity_one_distance_zero():
    assert qgram_similarity("machine", "machine") == 1.0
    assert qgram_distance("machine", "machine") == 0


def test_known_value_abc_abd():
    # Profiles differ in bc/c# vs bd/d#: L1 = 4? No: shared #a, ab.
    # diff = |bc|+|c#|+|bd|+|d#| = 4, totals 4+4=8 -> sim 0.5
    assert qgram_distance("abc", "abd") == 4
    assert qgram_similarity("abc", "abd") == pytest.approx(0.5)


def test_known_value_unpadded():
    # {ab,bc} vs {ab,bd}: diff=2, totals=4 -> 0.5
    assert qgram_similarity("abc", "abd", pad=False) == pytest.approx(0.5)
    assert qgram_distance("abc", "abd", pad=False) == 2


def test_disjoint_similarity_zero():
    assert qgram_similarity("abc", "xyz", pad=False) == 0.0


def test_symmetric_and_bounded():
    sim = qgram_similarity("kitten", "sitting", q=3)
    assert sim == qgram_similarity("sitting", "kitten", q=3)
    assert 0.0 < sim < 1.0
    assert qgram_distance("kitten", "sitting") == \
        qgram_distance("sitting", "kitten")


def test_case_flag():
    assert qgram_similarity("AbC", "abc") == 1.0
    assert qgram_similarity("AbC", "abc", lowercase=False) < 1.0


def test_empty_and_short_strings():
    # Padded empty string: profile {"##"} for q=3? text="####"? q-1=2
    # pads each side -> "####", trigrams: "###" x2.
    assert qgram_profile("", q=3) == Counter({"###": 2})
    assert qgram_similarity("", "") == 1.0
    assert qgram_similarity("a", "b") < 1.0
    # Unpadded, both shorter than q: equal -> 1, different -> 0.
    assert qgram_similarity("a", "a", q=5, pad=False) == 1.0
    assert qgram_similarity("a", "b", q=5, pad=False) == 0.0
    assert qgram_similarity("a", "abcde", q=5, pad=False) == 0.0


def test_larger_q_more_sensitive():
    typo = qgram_similarity("receive", "recieve", q=2)
    strict = qgram_similarity("receive", "recieve", q=4)
    assert strict < typo


def test_most_similar():
    ranked = most_similar("libary", ["liberty", "library", "diary"])
    assert ranked[0][0] == "library"
    assert ranked[0][1] == pytest.approx(0.8)
    assert len(most_similar("libary", ["library", "liberty"],
                             top_k=None)) == 2


def test_validation_errors():
    with pytest.raises(ValueError):
        qgram_profile("abc", q=0)
    with pytest.raises(TypeError):
        qgram_profile("abc", q=2.5)
    with pytest.raises(TypeError):
        qgram_profile(123)
    with pytest.raises(ValueError):
        qgram_profile("abc", pad_char="##")
    with pytest.raises(ValueError):
        most_similar("abc", [])
    with pytest.raises(TypeError):
        most_similar("abc", "abc")
