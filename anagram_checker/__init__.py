"""Anagram checking, grouping, and near-anagram detection."""

from .anagram_checker import (
    analyze,
    find_anagrams,
    group_anagrams,
    is_anagram,
    is_near_anagram,
    letter_difference,
    signature,
)

__all__ = ["analyze", "find_anagrams", "group_anagrams", "is_anagram",
           "is_near_anagram", "letter_difference", "signature"]
