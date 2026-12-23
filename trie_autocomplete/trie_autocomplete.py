"""Trie with frequency-ranked prefix autocomplete.

Words are stored case-insensitively (normalised to lower case). Each
inserted word carries a frequency: inserting an existing word again adds
to its frequency, and autocomplete ranks completions by frequency
(descending), breaking ties alphabetically.
"""


class _Node:
    __slots__ = ("children", "is_word", "frequency")

    def __init__(self):
        self.children = {}
        self.is_word = False
        self.frequency = 0


def _validate_word(word, name="word"):
    if not isinstance(word, str):
        raise TypeError(f"{name} must be a string, got {type(word).__name__}")
    if not word.strip():
        raise ValueError(f"{name} must not be empty")
    return word.strip().lower()


class Trie:
    """A prefix tree for word lookup and autocomplete."""

    def __init__(self, words=None):
        self._root = _Node()
        self._word_count = 0
        if words is not None:
            for word in words:
                self.insert(word)

    def insert(self, word, frequency=1):
        """Insert ``word``, adding ``frequency`` to its stored count."""
        word = _validate_word(word)
        if isinstance(frequency, bool) or not isinstance(frequency, int):
            raise TypeError("frequency must be an integer")
        if frequency <= 0:
            raise ValueError("frequency must be positive")
        node = self._root
        for ch in word:
            node = node.children.setdefault(ch, _Node())
        if not node.is_word:
            node.is_word = True
            self._word_count += 1
        node.frequency += frequency
        return node.frequency

    def _find_node(self, prefix):
        node = self._root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def search(self, word):
        """Return True if ``word`` was inserted as a complete word."""
        node = self._find_node(_validate_word(word))
        return bool(node and node.is_word)

    def __contains__(self, word):
        return isinstance(word, str) and bool(word.strip()) and self.search(word)

    def starts_with(self, prefix):
        """Return True if any stored word starts with ``prefix``."""
        if not isinstance(prefix, str):
            raise TypeError("prefix must be a string")
        if prefix == "":
            return self._word_count > 0
        return self._find_node(prefix.strip().lower()) is not None

    def frequency(self, word):
        """Return the stored frequency of ``word`` (0 if absent)."""
        node = self._find_node(_validate_word(word))
        return node.frequency if node and node.is_word else 0

    def autocomplete(self, prefix, limit=5):
        """Return up to ``limit`` completions of ``prefix``.

        Ranked by frequency descending, then alphabetically. An empty
        prefix returns the most frequent words overall.
        """
        if not isinstance(prefix, str):
            raise TypeError("prefix must be a string")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit must be an integer")
        if limit <= 0:
            raise ValueError("limit must be positive")
        prefix = prefix.strip().lower()
        node = self._find_node(prefix)
        if node is None:
            return []
        found = []
        stack = [(node, prefix)]
        while stack:
            current, word = stack.pop()
            if current.is_word:
                found.append((word, current.frequency))
            for ch, child in current.children.items():
                stack.append((child, word + ch))
        found.sort(key=lambda item: (-item[1], item[0]))
        return [word for word, _ in found[:limit]]

    def delete(self, word):
        """Remove ``word``; return True if it was present."""
        word = _validate_word(word)
        path = [self._root]
        node = self._root
        for ch in word:
            node = node.children.get(ch)
            if node is None:
                return False
            path.append(node)
        if not node.is_word:
            return False
        node.is_word = False
        node.frequency = 0
        self._word_count -= 1
        # Prune now-dead branches from the leaf upward.
        for depth in range(len(word), 0, -1):
            child = path[depth]
            if child.children or child.is_word:
                break
            del path[depth - 1].children[word[depth - 1]]
        return True

    @property
    def word_count(self):
        """Number of distinct words stored."""
        return self._word_count

    def __len__(self):
        return self._word_count
