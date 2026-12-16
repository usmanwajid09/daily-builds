"""Spache readability analyzer."""

from .spache_readability_analyzer import (
    FAMILIAR_WORDS,
    analyze_text,
    count_syllables,
    find_unfamiliar_words,
    interpret_spache,
    is_familiar_word,
    spache_from_counts,
    spache_score,
    split_sentences,
    tokenize_words,
)

__all__ = [
    "FAMILIAR_WORDS",
    "analyze_text",
    "count_syllables",
    "find_unfamiliar_words",
    "interpret_spache",
    "is_familiar_word",
    "spache_from_counts",
    "spache_score",
    "split_sentences",
    "tokenize_words",
]
