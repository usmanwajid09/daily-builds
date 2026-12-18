"""Tests for alliteration_detector."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from alliteration_detector.alliteration_detector import (
    alliteration_score,
    analyze_text,
    find_alliteration_runs,
    find_assonance,
    first_vowel,
    initial_sound,
)


def test_initial_sound_plain():
    assert initial_sound("Peter") == "p"
    assert initial_sound("apple") == "a"


def test_initial_sound_digraphs():
    assert initial_sound("ship") == "sh"
    assert initial_sound("cheese") == "ch"
    assert initial_sound("phone") == "f"
    assert initial_sound("fun") == "f"


def test_initial_sound_silent_letters():
    assert initial_sound("knight") == "n"
    assert initial_sound("gnome") == "n"
    assert initial_sound("write") == "r"
    assert initial_sound("psychology") == "s"


def test_initial_sound_soft_c_g():
    assert initial_sound("city") == "s"
    assert initial_sound("cat") == "k"
    assert initial_sound("gem") == "j"
    assert initial_sound("go") == "g"


def test_find_runs():
    runs = find_alliteration_runs("Peter Piper picked a peck")
    assert len(runs) == 1
    assert runs[0]["sound"] == "p"
    assert runs[0]["words"] == ["peter", "piper", "picked"]
    assert runs[0]["start_index"] == 0
    assert runs[0]["length"] == 3


def test_find_runs_sound_not_spelling():
    runs = find_alliteration_runs("phone funnels funny photos")
    assert len(runs) == 1
    assert runs[0]["sound"] == "f"
    assert runs[0]["length"] == 4


def test_find_runs_multiple_and_min_run():
    text = "big bad bear sat still"
    assert len(find_alliteration_runs(text)) == 2
    runs = find_alliteration_runs(text, min_run=3)
    assert len(runs) == 1 and runs[0]["sound"] == "b"


def test_find_runs_none():
    assert find_alliteration_runs("a quick brown fox") == []


def test_alliteration_score():
    assert alliteration_score("big bad bear") == 1.0
    assert alliteration_score("a quick brown fox") == 0.0
    assert alliteration_score("big bad dog") == pytest.approx(0.5)
    assert alliteration_score("solo") == 0.0


def test_first_vowel():
    assert first_vowel("cat") == "a"
    assert first_vowel("rhythm") is None


def test_find_assonance():
    groups = find_assonance("the cat sat on a mat")
    by_vowel = {g["vowel"]: g for g in groups}
    assert by_vowel["a"]["words"] == ["cat", "sat", "a", "mat"]
    assert by_vowel["a"]["count"] == 4


def test_find_assonance_min_count():
    assert find_assonance("cat dog", min_count=2) == []
    groups = find_assonance("cat bat dog log", min_count=2)
    assert [(g["vowel"], g["count"]) for g in groups] == [("a", 2), ("o", 2)]


def test_analyze_text():
    result = analyze_text("Peter Piper picked peppers")
    assert result["word_count"] == 4
    assert result["run_count"] == 1
    assert result["longest_run"] == 4
    assert result["score"] == 1.0
    assert result["most_common_initial"] == ("p", 4)


def test_validation():
    with pytest.raises(ValueError):
        find_alliteration_runs("")
    with pytest.raises(ValueError):
        find_alliteration_runs("big bad", min_run=1)
    with pytest.raises(ValueError):
        initial_sound("two words")
    with pytest.raises(ValueError):
        alliteration_score(None)
    with pytest.raises(ValueError):
        find_assonance("cat bat", min_count=1)
