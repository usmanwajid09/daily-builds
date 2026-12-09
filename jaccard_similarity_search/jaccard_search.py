"""Jaccard-similarity search over documents.

Documents and queries are represented as sets of word shingles
(n-grams; n=1 is plain tokens).  Similarity is
``|A & B| / |A | B|``; search returns the top-k documents at or
above a similarity threshold.
"""

import re

__all__ = ["tokenize", "shingles", "jaccard", "JaccardIndex", "CORPUS"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")

CORPUS = [
    ("python-intro", "Python is a popular programming language for "
                     "web development and data science"),
    ("python-data", "Python libraries make data analysis and machine "
                    "learning easier in Python"),
    ("cats", "Cats are small furry animals that sleep in the sun"),
    ("dogs", "Dogs are loyal animals that love long walks and games"),
    ("cooking", "Cooking rice with vegetables and spices makes a "
                "tasty dinner"),
    ("football", "Football fans cheer when their team scores a goal"),
]


def tokenize(text):
    """Lower-case alphanumeric tokens of *text* (must be non-empty)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        raise ValueError("text contains no tokens")
    return tokens


def _check_n(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("shingle size n must be an integer")
    if n < 1:
        raise ValueError("shingle size n must be at least 1")
    return n


def shingles(text, n=1):
    """Set of word n-gram tuples in *text*.

    If the text has fewer than n tokens, the whole token tuple is
    returned as a single shingle so short texts stay searchable.
    """
    _check_n(n)
    tokens = tokenize(text) if isinstance(text, str) else list(text)
    if not tokens:
        raise ValueError("text contains no tokens")
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a, b):
    """Jaccard similarity of two sets; two empty sets score 1.0."""
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class JaccardIndex:
    """Top-k / threshold Jaccard search over (doc_id, text) documents."""

    def __init__(self, documents, shingle_size=1):
        self.shingle_size = _check_n(shingle_size)
        if not documents:
            raise ValueError("documents must not be empty")
        self.doc_ids = []
        self.doc_shingles = []
        seen = set()
        for doc_id, text in documents:
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError("each document needs a non-empty string id")
            if doc_id in seen:
                raise ValueError(f"duplicate document id: {doc_id!r}")
            seen.add(doc_id)
            self.doc_ids.append(doc_id)
            self.doc_shingles.append(shingles(text, self.shingle_size))

    def __len__(self):
        return len(self.doc_ids)

    def search(self, query, top_k=5, threshold=0.0):
        """[(doc_id, similarity)] best first.

        Only documents with similarity > 0 and >= *threshold* are
        returned, at most *top_k* of them.  Ties break by doc_id.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) \
                or not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        query_shingles = shingles(query, self.shingle_size)
        scored = [(doc_id, jaccard(query_shingles, doc))
                  for doc_id, doc in zip(self.doc_ids, self.doc_shingles)]
        scored = [(d, s) for d, s in scored if s > 0 and s >= threshold]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]

    def similar_to(self, doc_id, top_k=5, threshold=0.0):
        """Documents most similar to an indexed document (excluding it)."""
        if doc_id not in self.doc_ids:
            raise ValueError(f"unknown document id: {doc_id!r}")
        idx = self.doc_ids.index(doc_id)
        # Reuse search logic on the stored shingle set directly.
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        scored = [(d, jaccard(self.doc_shingles[idx], doc))
                  for d, doc in zip(self.doc_ids, self.doc_shingles)
                  if d != doc_id]
        scored = [(d, s) for d, s in scored if s > 0 and s >= threshold]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]
