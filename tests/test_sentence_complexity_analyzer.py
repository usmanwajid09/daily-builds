"""Tests for sentence_complexity_analyzer.sentence_complexity_analyzer."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from sentence_complexity_analyzer.sentence_complexity_analyzer import (
    analyze_sentence,
    analyze_text,
    complexity_level,
    count_passive_constructions,
    count_syllables,
    split_sentences,
)


def test_split_sentences():
    text = "The cat sat. Did it sleep? Yes! It did"
    assert split_sentences(text) == [
        "The cat sat.", "Did it sleep?", "Yes!", "It did"]


def test_count_syllables():
    assert count_syllables("cat") == 1
    assert count_syllables("make") == 1      # silent e
    assert count_syllables("table") == 2
    assert count_syllables("complexity") == 4


def test_simple_sentence_score_hand_computed():
    # 6 words, no markers/passive, mean word length 17/6 < 4: score = 12.
    result = analyze_sentence("The cat sat on the mat.")
    assert result["word_count"] == 6
    assert result["clause_marker_count"] == 0
    assert result["passive_count"] == 0
    assert result["complexity_score"] == pytest.approx(12.0)
    assert result["level"] == "simple"


def test_long_word_bonus():
    # 2 words, mean length 4.5: 2*2 + 5*0.5 = 6.5.
    result = analyze_sentence("She smiled.")
    assert result["complexity_score"] == pytest.approx(6.5)


def test_clause_markers_counted():
    result = analyze_sentence(
        "She stayed because it rained while he slept.")
    assert result["clause_marker_count"] == 2
    assert result["clause_markers"] == {"because": 1, "while": 1}


def test_relative_pronoun_is_clause_marker():
    result = analyze_sentence("The book which she wrote sold well.")
    assert result["clause_markers"] == {"which": 1}


def test_passive_voice_detected():
    result = analyze_sentence("The report was written by the committee.")
    assert result["passive_count"] == 1
    assert result["is_passive"] is True


def test_passive_with_adverb_and_irregular():
    assert count_passive_constructions(
        ["it", "was", "quickly", "written"]) == 1
    assert count_passive_constructions(
        ["the", "window", "was", "broken"]) == 1


def test_active_voice_not_passive():
    result = analyze_sentence("The committee wrote the report.")
    assert result["passive_count"] == 0
    assert result["is_passive"] is False


def test_complex_sentence_scores_higher():
    simple = analyze_sentence("The cat sat.")
    complex_ = analyze_sentence(
        "The report was written because the data, which had been "
        "collected over months, suggested that the policy was failing "
        "although it was well intentioned.")
    assert complex_["complexity_score"] > simple["complexity_score"]
    assert complex_["level"] in ("complex", "very complex")


def test_complexity_level_boundaries():
    assert complexity_level(0) == "simple"
    assert complexity_level(24.9) == "simple"
    assert complexity_level(25) == "moderate"
    assert complexity_level(50) == "complex"
    assert complexity_level(75) == "very complex"
    assert complexity_level(100) == "very complex"


def test_analyze_text_summary():
    result = analyze_text("The cat sat on the mat. She smiled.")
    assert result["sentence_count"] == 2
    assert result["total_words"] == 8
    assert result["mean_sentence_length"] == pytest.approx(4.0)
    assert result["median_sentence_length"] == pytest.approx(4.0)
    assert result["min_sentence_length"] == 2
    assert result["max_sentence_length"] == 6
    assert result["passive_sentence_ratio"] == pytest.approx(0.0)
    assert result["level_counts"] == {"simple": 2}


def test_flesch_reading_ease_hand_computed():
    # 3 words, 1 sentence, 3 syllables:
    # 206.835 - 1.015*3 - 84.6*1 = 119.19
    result = analyze_text("The cat sat.")
    assert result["flesch_reading_ease"] == pytest.approx(119.19, abs=0.01)


def test_passive_ratio_in_document():
    result = analyze_text(
        "The report was written. The committee approved it.")
    assert result["passive_sentence_ratio"] == pytest.approx(0.5)


def test_empty_text_raises():
    with pytest.raises(ValueError):
        analyze_text("")
    with pytest.raises(ValueError):
        analyze_sentence("   ")
    with pytest.raises(ValueError):
        split_sentences("123 ...")


def test_invalid_level_score_raises():
    with pytest.raises(ValueError):
        complexity_level(101)
    with pytest.raises(ValueError):
        complexity_level(-1)
    with pytest.raises(ValueError):
        count_syllables("")
