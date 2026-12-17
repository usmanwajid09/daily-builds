"""Tests for consonant_cluster_analyzer."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from consonant_cluster_analyzer.consonant_cluster_analyzer import (
    analyze_text,
    analyze_word,
    cluster_frequency,
    find_clusters,
    max_cluster_length,
    pronounceability_score,
)


def test_no_clusters_in_cv_word():
    assert find_clusters("banana") == []
    assert max_cluster_length("banana") == 1


def test_onset_cluster():
    clusters = find_clusters("street")
    assert clusters == [{"cluster": "str", "start": 0, "end": 3,
                         "length": 3, "position": "onset"}]


def test_onset_and_coda():
    clusters = find_clusters("splash")
    assert [(c["cluster"], c["position"]) for c in clusters] == [
        ("spl", "onset"), ("sh", "coda")]


def test_medial_cluster():
    clusters = find_clusters("atlas")
    assert [(c["cluster"], c["position"]) for c in clusters] == [
        ("tl", "medial")]


def test_strengths_max_cluster():
    assert max_cluster_length("strengths") == 5
    profile = analyze_word("strengths")
    assert profile["onset"] == "str"
    assert profile["coda"] == "ngths"


def test_all_vowels_word():
    assert max_cluster_length("aeiou") == 0
    assert find_clusters("aeiou") == []


def test_min_length_filter():
    assert find_clusters("street", min_length=4) == []
    singles = find_clusters("banana", min_length=1)
    assert [c["cluster"] for c in singles] == ["b", "n", "n"]


def test_analyze_word_counts():
    profile = analyze_word("street")
    assert profile["vowel_count"] == 2
    assert profile["consonant_count"] == 4
    assert profile["consonant_ratio"] == pytest.approx(4 / 6)


def test_pronounceability_easy_word():
    assert pronounceability_score("banana") == 1.0


def test_pronounceability_hard_words_lower():
    assert pronounceability_score("strengths") < pronounceability_score("street")
    assert pronounceability_score("rhythm") < pronounceability_score("banana")


def test_pronounceability_bounds():
    for word in ["a", "strengths", "bcdfghjklmnpqrstvwxyz", "aeiou"]:
        assert 0.0 <= pronounceability_score(word) <= 1.0


def test_cluster_frequency():
    freq = cluster_frequency("street strong string")
    assert freq["str"] == 3
    assert freq["ng"] == 2


def test_analyze_text():
    stats = analyze_text("the street is strong")
    assert stats["word_count"] == 4
    assert stats["max_cluster_length"] == 3
    assert stats["most_common_cluster"][0] == "str"
    assert stats["words_with_clusters"] == 3  # the, street, strong


def test_analyze_text_no_clusters():
    stats = analyze_text("a banana a day")
    assert stats["total_clusters"] == 0
    assert stats["most_common_cluster"] is None
    assert stats["avg_cluster_length"] == 0.0


def test_case_and_apostrophe():
    assert find_clusters("STREET")[0]["cluster"] == "str"
    assert analyze_word("don't")["word"] == "dont"


def test_invalid_word_raises():
    with pytest.raises(ValueError, match="empty"):
        find_clusters(" ")
    with pytest.raises(ValueError, match="letters only"):
        find_clusters("abc123")
    with pytest.raises(ValueError, match="must be a string"):
        find_clusters(None)


def test_invalid_min_length_and_text_raise():
    with pytest.raises(ValueError, match="min_length"):
        find_clusters("street", min_length=0)
    with pytest.raises(ValueError, match="at least one word"):
        analyze_text("123 !!!")
