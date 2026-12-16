"""Automated Readability Index analyzer."""

from .automated_readability_index import (
    analyze_text,
    ari_from_counts,
    automated_readability_index,
    count_characters,
    count_syllables,
    interpret_ari,
    split_sentences,
    tokenize_words,
)

__all__ = [
    "analyze_text",
    "ari_from_counts",
    "automated_readability_index",
    "count_characters",
    "count_syllables",
    "interpret_ari",
    "split_sentences",
    "tokenize_words",
]
