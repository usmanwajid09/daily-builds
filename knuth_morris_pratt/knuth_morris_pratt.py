"""Knuth-Morris-Pratt string search.

Finds every occurrence of a pattern in a text in O(n + m) time using the
LPS (longest proper prefix which is also a suffix) table, including
overlapping matches. Matching is case-sensitive.
"""


def _validate(text, pattern):
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be a string, got {type(pattern).__name__}")
    if pattern == "":
        raise ValueError("pattern must not be empty")


def build_lps(pattern):
    """Return the LPS table for ``pattern``.

    ``lps[i]`` is the length of the longest proper prefix of
    ``pattern[:i + 1]`` that is also a suffix of it.
    """
    if not isinstance(pattern, str):
        raise TypeError(f"pattern must be a string, got {type(pattern).__name__}")
    if pattern == "":
        raise ValueError("pattern must not be empty")
    lps = [0] * len(pattern)
    length = 0
    i = 1
    while i < len(pattern):
        if pattern[i] == pattern[length]:
            length += 1
            lps[i] = length
            i += 1
        elif length > 0:
            length = lps[length - 1]
        else:
            lps[i] = 0
            i += 1
    return lps


def find_all(text, pattern):
    """Return start indices of all (including overlapping) matches."""
    _validate(text, pattern)
    if len(pattern) > len(text):
        return []
    lps = build_lps(pattern)
    matches = []
    j = 0  # length of current partial match
    for i, ch in enumerate(text):
        while j > 0 and ch != pattern[j]:
            j = lps[j - 1]
        if ch == pattern[j]:
            j += 1
        if j == len(pattern):
            matches.append(i - j + 1)
            j = lps[j - 1]
    return matches


def find_first(text, pattern):
    """Return the start index of the first match, or -1 if none."""
    matches = find_all(text, pattern)
    return matches[0] if matches else -1


def count_occurrences(text, pattern):
    """Return how many times ``pattern`` occurs in ``text`` (with overlaps)."""
    return len(find_all(text, pattern))
