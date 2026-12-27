"""Rabin-Karp rolling-hash substring search, from scratch.

Average O(n + m). Hash matches are always verified character-by-character,
so results are exact; hash matches that fail verification are counted as
spurious hits.
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class SearchResult:
    occurrences: list = field(default_factory=list)
    spurious_hits: int = 0
    hash_hits: int = 0


def _validate(text, pattern, base, mod):
    if not isinstance(text, str) or not isinstance(pattern, str):
        raise ValueError("text and pattern must be strings")
    if not pattern:
        raise ValueError("pattern must not be empty")
    if isinstance(base, bool) or not isinstance(base, int) or base < 2:
        raise ValueError("base must be an integer >= 2")
    if isinstance(mod, bool) or not isinstance(mod, int) or mod <= 1:
        raise ValueError("mod must be an integer > 1")


def _hash(s, base, mod):
    h = 0
    for ch in s:
        h = (h * base + ord(ch)) % mod
    return h


def search_with_stats(text, pattern, base=256, mod=1_000_000_007):
    """Return a SearchResult with all occurrence indices and hit counts."""
    _validate(text, pattern, base, mod)
    n, m = len(text), len(pattern)
    result = SearchResult()
    if m > n:
        return result
    pattern_hash = _hash(pattern, base, mod)
    window_hash = _hash(text[:m], base, mod)
    high = pow(base, m - 1, mod)  # place value of the outgoing character
    for i in range(n - m + 1):
        if window_hash == pattern_hash:
            result.hash_hits += 1
            if text[i:i + m] == pattern:
                result.occurrences.append(i)
            else:
                result.spurious_hits += 1
        if i < n - m:
            window_hash = ((window_hash - ord(text[i]) * high) * base
                           + ord(text[i + m])) % mod
    return result


def rabin_karp_search(text, pattern, base=256, mod=1_000_000_007):
    """All start indices where ``pattern`` occurs in ``text`` (overlaps included)."""
    return search_with_stats(text, pattern, base, mod).occurrences


def multi_pattern_search(text, patterns, base=256, mod=1_000_000_007):
    """Search for several patterns; returns {pattern: [indices]}."""
    if not isinstance(patterns, (list, tuple)) or not patterns:
        raise ValueError("patterns must be a non-empty list or tuple")
    return {p: rabin_karp_search(text, p, base, mod) for p in patterns}


class RabinKarpSearcher:
    """Reusable searcher with fixed hash parameters."""

    def __init__(self, base=256, mod=1_000_000_007):
        _validate("", "x", base, mod)
        self.base, self.mod = base, mod

    def search(self, text, pattern):
        return rabin_karp_search(text, pattern, self.base, self.mod)

    def search_with_stats(self, text, pattern):
        return search_with_stats(text, pattern, self.base, self.mod)
