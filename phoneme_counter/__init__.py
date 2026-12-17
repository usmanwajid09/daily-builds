"""Heuristic grapheme-to-phoneme mapping and phoneme counting."""

from .phoneme_counter import (
    VOWEL_PHONEMES,
    analyze_text,
    analyze_word,
    compare_words,
    count_phonemes,
    grapheme_to_phonemes,
    phoneme_frequency,
)

__all__ = [
    "VOWEL_PHONEMES",
    "analyze_text",
    "analyze_word",
    "compare_words",
    "count_phonemes",
    "grapheme_to_phonemes",
    "phoneme_frequency",
]
