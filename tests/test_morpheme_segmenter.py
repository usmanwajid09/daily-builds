"""Tests for morpheme_segmenter."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from morpheme_segmenter.morpheme_segmenter import (
    analyze_word,
    morpheme_stats,
    segment_text,
    segment_word,
)


def test_prefix_segmentation():
    assert segment_word("unhappy") == ["un", "happy"]
    assert segment_word("preview") == ["pre", "view"]


def test_suffix_segmentation():
    assert segment_word("quickly") == ["quick", "ly"]
    assert segment_word("kindness") == ["kind", "ness"]


def test_doubling_undoubled():
    assert segment_word("running") == ["run", "ing"]
    assert segment_word("stopped") == ["stop", "ed"]


def test_silent_e_restored():
    assert segment_word("making") == ["make", "ing"]
    assert segment_word("writing") == ["write", "ing"]


def test_y_restoration():
    assert segment_word("studies") == ["study", "es"]
    assert segment_word("happier") == ["happy", "er"]


def test_prefix_and_suffix():
    assert segment_word("unhappiness") == ["un", "happy", "ness"]


def test_stacked_suffixes():
    assert segment_word("teachers") == ["teach", "er", "s"]


def test_plural_variants():
    assert segment_word("cats") == ["cat", "s"]
    assert segment_word("boxes") == ["box", "es"]


def test_short_root_guard():
    assert segment_word("king") == ["king"]
    assert segment_word("red") == ["red"]


def test_non_plural_s_not_stripped():
    assert segment_word("class") == ["class"]
    assert segment_word("bus") == ["bus"]


def test_two_letter_root_after_prefix():
    assert segment_word("redo") == ["re", "do"]


def test_analyze_word_fields():
    result = analyze_word("unhappiness")
    assert result["prefix"] == "un"
    assert result["root"] == "happy"
    assert result["suffixes"] == ["ness"]
    assert result["morpheme_count"] == 3


def test_plain_word_single_morpheme():
    result = analyze_word("dog")
    assert result["morphemes"] == ["dog"]
    assert result["prefix"] is None
    assert result["suffixes"] == []


def test_segment_text():
    results = segment_text("Unhappy teachers run")
    assert [r["word"] for r in results] == ["unhappy", "teachers", "run"]
    assert results[0]["morphemes"] == ["un", "happy"]


def test_morpheme_stats():
    stats = morpheme_stats("unhappy teachers running")
    assert stats["word_count"] == 3
    assert stats["total_morphemes"] == 2 + 3 + 2
    assert stats["multi_morpheme_words"] == 3
    assert dict(stats["common_suffixes"])["s"] == 1
    assert dict(stats["common_prefixes"]) == {"un": 1}


def test_case_insensitive():
    assert segment_word("UNHAPPY") == ["un", "happy"]


def test_invalid_word_raises():
    with pytest.raises(ValueError, match="empty"):
        segment_word("")
    with pytest.raises(ValueError, match="letters only"):
        segment_word("abc123")
    with pytest.raises(ValueError, match="must be a string"):
        segment_word(None)


def test_empty_text_raises():
    with pytest.raises(ValueError, match="at least one word"):
        morpheme_stats("123 !!!")
