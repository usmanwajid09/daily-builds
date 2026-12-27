"""Manacher's algorithm: all palindromic radii in O(n), from scratch.

d1[i] = number of odd-length palindromes centred at i (radius count).
d2[i] = number of even-length palindromes centred between i-1 and i.
"""
from __future__ import annotations


def _validate(s):
    if not isinstance(s, str):
        raise ValueError("input must be a string")


def manacher_radii(s):
    """Return (d1, d2) radius arrays for string ``s``."""
    _validate(s)
    n = len(s)
    d1 = [0] * n
    left, right = 0, -1
    for i in range(n):
        k = 1 if i > right else min(d1[left + right - i], right - i + 1)
        while i - k >= 0 and i + k < n and s[i - k] == s[i + k]:
            k += 1
        d1[i] = k
        if i + k - 1 > right:
            left, right = i - k + 1, i + k - 1
    d2 = [0] * n
    left, right = 0, -1
    for i in range(n):
        k = 0 if i > right else min(d2[left + right - i + 1], right - i + 1)
        while i - k - 1 >= 0 and i + k < n and s[i - k - 1] == s[i + k]:
            k += 1
        d2[i] = k
        if i + k - 1 > right:
            left, right = i - k, i + k - 1
    return d1, d2


def longest_palindromic_substring(s):
    """First longest palindromic substring ('' for empty input)."""
    _validate(s)
    if not s:
        return ""
    d1, d2 = manacher_radii(s)
    best_start, best_len = 0, 1
    for i, radius in enumerate(d1):
        length = 2 * radius - 1
        if length > best_len:
            best_len, best_start = length, i - radius + 1
    for i, radius in enumerate(d2):
        length = 2 * radius
        if length > best_len:
            best_len, best_start = length, i - radius
    return s[best_start:best_start + best_len]


def count_palindromic_substrings(s):
    """Total number of palindromic substrings, counted by occurrence."""
    _validate(s)
    d1, d2 = manacher_radii(s)
    return sum(d1) + sum(d2)


def is_palindrome(s):
    _validate(s)
    return s == s[::-1]


class ManacherPalindrome:
    """Precompute radii once, then answer queries about one string."""

    def __init__(self, s):
        _validate(s)
        self.s = s
        self.d1, self.d2 = manacher_radii(s)

    def longest(self):
        return longest_palindromic_substring(self.s)

    def count(self):
        return sum(self.d1) + sum(self.d2)
