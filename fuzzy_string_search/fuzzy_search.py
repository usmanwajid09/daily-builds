"""Fuzzy string search combining Levenshtein and trigram similarity.

The combined score is ``0.6 * edit_similarity + 0.4 * trigram_jaccard``
where edit similarity is ``1 - distance / max(len(a), len(b))``.
Identical strings score 1.0; unrelated strings score near 0.
"""
from __future__ import annotations


def _validate_pair(a, b):
    for value in (a, b):
        if not isinstance(value, str):
            raise TypeError("strings to compare must be str")


def levenshtein(a, b, case_sensitive=False):
    """Edit distance (insert/delete/substitute) between *a* and *b*."""
    _validate_pair(a, b)
    if not case_sensitive:
        a, b = a.lower(), b.lower()
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1,          # delete
                               current[j - 1] + 1,       # insert
                               previous[j - 1] + (ca != cb)))  # substitute
        previous = current
    return previous[-1]


def trigrams(text, case_sensitive=False):
    """Character trigrams of *text*, padded with two leading spaces
    and one trailing space (so prefixes/suffixes count)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        raise ValueError("text must not be empty")
    padded = "  " + (text if case_sensitive else text.lower()) + " "
    return {padded[i:i + 3] for i in range(len(padded) - 2)}


def trigram_similarity(a, b, case_sensitive=False):
    """Jaccard similarity of the trigram sets of *a* and *b*."""
    _validate_pair(a, b)
    if not a or not b:
        raise ValueError("strings must not be empty")
    set_a, set_b = trigrams(a, case_sensitive), trigrams(b, case_sensitive)
    return len(set_a & set_b) / len(set_a | set_b)


def similarity(a, b, case_sensitive=False):
    """Combined fuzzy similarity in ``[0, 1]``."""
    _validate_pair(a, b)
    if not a or not b:
        raise ValueError("strings must not be empty")
    edit_sim = 1.0 - levenshtein(a, b, case_sensitive) / max(len(a), len(b))
    return 0.6 * edit_sim + 0.4 * trigram_similarity(a, b, case_sensitive)


class FuzzySearcher:
    """Search a fixed list of strings for approximate matches."""

    def __init__(self, items, case_sensitive=False):
        if isinstance(items, (str, bytes)) or not hasattr(items, "__iter__"):
            raise TypeError("items must be an iterable of strings")
        self.items = list(items)
        if not self.items:
            raise ValueError("items must not be empty")
        for item in self.items:
            if not isinstance(item, str) or not item:
                raise ValueError("every item must be a non-empty string")
        self.case_sensitive = bool(case_sensitive)

    def search(self, query, threshold=0.5, top_k=5):
        """Return ``(item, score)`` pairs with score >= *threshold*,
        best first (ties broken alphabetically)."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) \
                or not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        scored = [(item, similarity(query, item, self.case_sensitive))
                  for item in self.items]
        scored = [(i, s) for i, s in scored if s >= threshold]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k]


def fuzzy_search(query, items, threshold=0.5, top_k=5, case_sensitive=False):
    """Convenience wrapper around :class:`FuzzySearcher`."""
    return FuzzySearcher(items, case_sensitive=case_sensitive).search(
        query, threshold=threshold, top_k=top_k)


CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad",
          "Multan", "Peshawar", "Quetta", "Hyderabad", "Gujranwala"]
