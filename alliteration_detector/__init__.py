"""Alliteration runs/score and assonance detection."""

from .alliteration_detector import (
    alliteration_score,
    analyze_text,
    find_alliteration_runs,
    find_assonance,
    first_vowel,
    initial_sound,
)

__all__ = ["alliteration_score", "analyze_text", "find_alliteration_runs",
           "find_assonance", "first_vowel", "initial_sound"]
