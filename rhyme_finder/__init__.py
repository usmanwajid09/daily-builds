"""Rhyme detection and poem rhyme-scheme analysis."""

from .rhyme_finder import (
    analyze_poem,
    end_word,
    find_rhymes,
    is_perfect_rhyme,
    is_slant_rhyme,
    rhyme_key,
    rhyme_scheme,
    rhyme_type,
)

__all__ = ["analyze_poem", "end_word", "find_rhymes", "is_perfect_rhyme",
           "is_slant_rhyme", "rhyme_key", "rhyme_scheme", "rhyme_type"]
