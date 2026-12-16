"""Fry readability graph analyzer (linear approximation)."""

from .fry_readability_analyzer import (
    GRAPH_SENTENCE_RANGE,
    GRAPH_SYLLABLE_RANGE,
    analyze_text,
    count_syllables,
    estimate_fry_grade,
    fry_score,
    in_graph_range,
    interpret_fry,
    split_sentences,
    tokenize_words,
)

__all__ = [
    "GRAPH_SENTENCE_RANGE",
    "GRAPH_SYLLABLE_RANGE",
    "analyze_text",
    "count_syllables",
    "estimate_fry_grade",
    "fry_score",
    "in_graph_range",
    "interpret_fry",
    "split_sentences",
    "tokenize_words",
]
