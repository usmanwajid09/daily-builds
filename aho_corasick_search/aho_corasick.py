"""Aho-Corasick multi-pattern string search.

Builds a trie of the patterns plus failure links (breadth-first), so
a text is scanned once in O(len(text) + matches) no matter how many
patterns there are, and overlapping matches are all reported.
Matching is case-sensitive.  Duplicate patterns are de-duplicated
(first occurrence kept) so each distinct pattern is reported once
per occurrence.  Match end indices are exclusive, like slices.
"""

from collections import deque

__all__ = ["AhoCorasick"]


class _Node:
    __slots__ = ("children", "fail", "outputs")

    def __init__(self):
        self.children = {}
        self.fail = None
        self.outputs = []      # patterns ending at this node


class AhoCorasick:
    """Search for many patterns in a text in a single pass."""

    def __init__(self, patterns):
        if isinstance(patterns, str):
            raise TypeError("patterns must be a sequence of strings, "
                            "not a single string")
        try:
            patterns = list(patterns)
        except TypeError:
            raise TypeError("patterns must be a sequence of strings")
        if not patterns:
            raise ValueError("patterns must not be empty")
        for pattern in patterns:
            if not isinstance(pattern, str):
                raise TypeError("every pattern must be a string")
            if not pattern:
                raise ValueError("patterns must not contain empty strings")
        # De-duplicate, preserving first-occurrence order.
        self.patterns = list(dict.fromkeys(patterns))
        self._root = _Node()
        self._root.fail = self._root
        for pattern in self.patterns:
            node = self._root
            for char in pattern:
                node = node.children.setdefault(char, _Node())
            node.outputs.append(pattern)
        self._build_failure_links()

    def _build_failure_links(self):
        queue = deque()
        for child in self._root.children.values():
            child.fail = self._root
            queue.append(child)
        while queue:
            node = queue.popleft()
            # Inherit patterns ending at the failure target (suffixes).
            node.outputs = node.outputs + node.fail.outputs
            node.outputs.sort(key=len, reverse=True)
            for char, child in node.children.items():
                fallback = node.fail
                while fallback is not self._root and char not in fallback.children:
                    fallback = fallback.fail
                child.fail = fallback.children.get(char, self._root)
                queue.append(child)

    def __len__(self):
        return len(self.patterns)

    def __contains__(self, pattern):
        return pattern in self.patterns

    def find_all(self, text):
        """All matches as ``(pattern, start, end)``, end exclusive.

        Ordered by end position; matches ending at the same position
        are longest-pattern first.  An empty text returns ``[]``.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        matches = []
        node = self._root
        for index, char in enumerate(text):
            while node is not self._root and char not in node.children:
                node = node.fail
            node = node.children.get(char, self._root)
            for pattern in node.outputs:
                matches.append((pattern, index - len(pattern) + 1, index + 1))
        return matches

    def count(self, text):
        """Occurrence count per pattern (zeros included), as a dict."""
        counts = {pattern: 0 for pattern in self.patterns}
        for pattern, _, _ in self.find_all(text):
            counts[pattern] += 1
        return counts
