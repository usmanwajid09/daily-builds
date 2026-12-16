"""Linsear Write readability analyzer."""

from .linsear_write_analyzer import (
    SAMPLE_WORDS,
    analyze_text,
    count_easy_hard,
    count_syllables,
    interpret_linsear_write,
    is_hard_word,
    linsear_write_from_counts,
    linsear_write_score,
    make_samples,
    split_sentences,
    tokenize_words,
)

__all__ = [
    "SAMPLE_WORDS",
    "analyze_text",
    "count_easy_hard",
    "count_syllables",
    "interpret_linsear_write",
    "is_hard_word",
    "linsear_write_from_counts",
    "linsear_write_score",
    "make_samples",
    "split_sentences",
    "tokenize_words",
]
