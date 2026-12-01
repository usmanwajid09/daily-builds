"""Tests for textrank_summarizer.model."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from textrank_summarizer.model import (
    SAMPLE_TEXT,
    TextRankSummarizer,
    split_sentences,
    summarize,
)


def test_split_sentences_counts_correctly():
    assert len(split_sentences(SAMPLE_TEXT)) == 10
    assert split_sentences("One. Two! Three?")[2] == "Three?"


def test_split_sentences_rejects_empty():
    with pytest.raises(ValueError):
        split_sentences("   ")


def test_split_sentences_rejects_non_string():
    with pytest.raises(TypeError):
        split_sentences(42)


def test_summary_has_requested_length():
    summary = TextRankSummarizer(SAMPLE_TEXT).summarize(3)
    assert len(summary) == 3


def test_summary_sentences_come_from_original_in_order():
    summarizer = TextRankSummarizer(SAMPLE_TEXT)
    summary = summarizer.summarize(3)
    indices = [summarizer.sentences.index(sentence) for sentence in summary]
    assert indices == sorted(indices)
    assert len(set(indices)) == 3


def test_summary_top_sentence_is_the_top_ranked_one():
    summarizer = TextRankSummarizer(SAMPLE_TEXT)
    top_sentence, _score = summarizer.ranked_sentences()[0]
    assert summarizer.summarize(1) == [top_sentence]


def test_top_ranked_sentence_is_central():
    top_sentence, _score = TextRankSummarizer(SAMPLE_TEXT).ranked_sentences()[0]
    assert "training data" in top_sentence


def test_scores_sum_to_one():
    total = sum(score for _s, score in
                TextRankSummarizer(SAMPLE_TEXT).ranked_sentences())
    assert abs(total - 1.0) < 1e-9


def test_ranked_sentences_sorted_by_score():
    ranked = TextRankSummarizer(SAMPLE_TEXT).ranked_sentences()
    scores = [score for _s, score in ranked]
    assert scores == sorted(scores, reverse=True)


def test_num_sentences_larger_than_text_returns_all():
    assert len(TextRankSummarizer(SAMPLE_TEXT).summarize(99)) == 10


def test_num_sentences_must_be_positive():
    with pytest.raises(ValueError):
        TextRankSummarizer(SAMPLE_TEXT).summarize(0)


def test_summarize_helper_matches_class():
    assert summarize(SAMPLE_TEXT, 2) == \
        TextRankSummarizer(SAMPLE_TEXT).summarize(2)


def test_single_sentence_text_summarizes_to_itself():
    assert summarize("Only one sentence here.", 3) == ["Only one sentence here."]


def test_invalid_damping_rejected():
    with pytest.raises(ValueError):
        TextRankSummarizer(SAMPLE_TEXT, damping=1.5)
