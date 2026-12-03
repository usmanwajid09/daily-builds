"""Palindrome finding: longest palindromic substring, all palindromic
substrings, and palindrome-sentence checks.

The substring search uses expand-around-centre (O(n^2) time, O(1) extra
space): every centre (single character and between two characters) is
expanded while the ends match.
"""

import re


def _validate_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string, got %s" % type(text).__name__)
    if not text:
        raise ValueError("text must not be empty")


def _expand(text, left, right):
    while left >= 0 and right < len(text) and text[left] == text[right]:
        left -= 1
        right += 1
    return text[left + 1:right]


def longest_palindromic_substring(text):
    """The longest palindromic substring of *text* (first one on ties)."""
    _validate_text(text)
    best = text[0]
    for centre in range(len(text)):
        for candidate in (_expand(text, centre, centre),
                          _expand(text, centre, centre + 1)):
            if len(candidate) > len(best):
                best = candidate
    return best


def all_palindromic_substrings(text, min_length=3):
    """All distinct palindromic substrings of length >= *min_length*.

    Returned longest first, then alphabetically.
    """
    _validate_text(text)
    if not isinstance(min_length, int) or isinstance(min_length, bool) \
            or min_length < 1:
        raise ValueError("min_length must be a positive integer")
    found = set()
    for centre in range(len(text)):
        for left, right in ((centre, centre), (centre, centre + 1)):
            lo, hi = left, right
            while lo >= 0 and hi < len(text) and text[lo] == text[hi]:
                if hi - lo + 1 >= min_length:
                    found.add(text[lo:hi + 1])
                lo -= 1
                hi += 1
    return sorted(found, key=lambda s: (-len(s), s))


def is_palindrome_sentence(text):
    """True if *text* reads the same forwards and backwards ignoring
    case, spaces and punctuation (e.g. "A man, a plan, a canal: Panama").
    """
    _validate_text(text)
    cleaned = re.sub(r"[^a-z0-9]", "", text.lower())
    if not cleaned:
        raise ValueError("text must contain at least one letter or digit")
    return cleaned == cleaned[::-1]


def count_palindromic_substrings(text, min_length=3):
    """Number of distinct palindromic substrings of length >= min_length."""
    return len(all_palindromic_substrings(text, min_length))


__all__ = [
    "all_palindromic_substrings",
    "count_palindromic_substrings",
    "is_palindrome_sentence",
    "longest_palindromic_substring",
]
