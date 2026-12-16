"""Raygor Estimate Graph readability analyzer (linear approximation)."""

from .raygor_readability_analyzer import (
    GRAPH_LONG_WORD_RANGE,
    GRAPH_SENTENCE_RANGE,
    LONG_WORD_MIN_LETTERS,
    analyze_text,
    count_syllables,
    estimate_raygor_grade,
    find_long_words,
    in_graph_range,
    interpret_raygor,
    is_long_word,
    raygor_score,
    split_sentences,
    tokenize_words,
)

__all__ = [
    "GRAPH_LONG_WORD_RANGE",
    "GRAPH_SENTENCE_RANGE",
    "LONG_WORD_MIN_LETTERS",
    "analyze_text",
    "count_syllables",
    "estimate_raygor_grade",
    "find_long_words",
    "in_graph_range",
    "interpret_raygor",
    "is_long_word",
    "raygor_score",
    "split_sentences",
    "tokenize_words",
]
