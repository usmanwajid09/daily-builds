"""Anagram finder over a built-in list of common English words."""
from .anagrams import (
    WORD_LIST,
    build_index,
    find_anagram_groups,
    find_anagrams,
    is_anagram,
)

__all__ = [
    "WORD_LIST",
    "build_index",
    "find_anagram_groups",
    "find_anagrams",
    "is_anagram",
]
