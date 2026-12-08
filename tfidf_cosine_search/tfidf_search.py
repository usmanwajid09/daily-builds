"""TF-IDF index with cosine-similarity search, from scratch.

Term frequency is ``count / document length``; inverse document
frequency uses smoothing, ``log((1 + N) / (1 + df)) + 1``, so every
known term has positive weight. Documents and queries are sparse
``{term: weight}`` vectors compared by cosine similarity.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase alphanumeric tokens of *text*."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = _TOKEN.findall(text.lower())
    if not tokens:
        raise ValueError("text contains no alphanumeric tokens")
    return tokens


class TfidfIndex:
    """A small TF-IDF search index over named documents."""

    def __init__(self, documents=None):
        self._docs = {}          # doc_id -> Counter of terms
        self._lengths = {}       # doc_id -> token count
        if documents is not None:
            if not hasattr(documents, "items"):
                raise TypeError("documents must be a mapping of doc_id to text")
            for doc_id, text in documents.items():
                self.add_document(doc_id, text)

    # -- indexing -----------------------------------------------------
    def add_document(self, doc_id, text):
        """Add one document; ids must be unique non-empty strings."""
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        if doc_id in self._docs:
            raise ValueError(f"duplicate doc_id: {doc_id!r}")
        tokens = tokenize(text)
        self._docs[doc_id] = Counter(tokens)
        self._lengths[doc_id] = len(tokens)
        return self

    def add_documents(self, documents):
        if not hasattr(documents, "items"):
            raise TypeError("documents must be a mapping of doc_id to text")
        for doc_id, text in documents.items():
            self.add_document(doc_id, text)
        return self

    @property
    def num_docs(self):
        return len(self._docs)

    @property
    def document_ids(self):
        return sorted(self._docs)

    @property
    def vocabulary(self):
        vocab = set()
        for counts in self._docs.values():
            vocab.update(counts)
        return sorted(vocab)

    def document_frequency(self, term):
        if not isinstance(term, str) or not term:
            raise ValueError("term must be a non-empty string")
        term = term.lower()
        return sum(1 for counts in self._docs.values() if term in counts)

    def idf(self, term):
        """Smoothed inverse document frequency of *term*."""
        if self.num_docs == 0:
            raise ValueError("index is empty")
        df = self.document_frequency(term)
        return math.log((1 + self.num_docs) / (1 + df)) + 1.0

    # -- vectors ------------------------------------------------------
    def _vector(self, counts, length):
        return {t: (c / length) * self.idf(t) for t, c in counts.items()}

    def document_vector(self, doc_id):
        if doc_id not in self._docs:
            raise KeyError(f"unknown doc_id: {doc_id!r}")
        return self._vector(self._docs[doc_id], self._lengths[doc_id])

    def query_vector(self, query):
        tokens = tokenize(query)
        known = Counter(t for t in tokens if self.document_frequency(t) > 0)
        if not known:
            return {}
        return self._vector(known, len(tokens))

    @staticmethod
    def cosine_similarity(vec_a, vec_b):
        """Cosine similarity of two sparse ``{term: weight}`` dicts."""
        for vec in (vec_a, vec_b):
            if not hasattr(vec, "items"):
                raise TypeError("vectors must be mappings of term to weight")
        dot = sum(w * vec_b.get(t, 0.0) for t, w in vec_a.items())
        norm_a = math.sqrt(sum(w * w for w in vec_a.values()))
        norm_b = math.sqrt(sum(w * w for w in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    # -- search -------------------------------------------------------
    def search(self, query, top_k=5):
        """Return up to *top_k* ``(doc_id, cosine)`` pairs, best first.

        Only documents with positive similarity are returned, so an
        out-of-vocabulary query returns ``[]``.
        """
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if self.num_docs == 0:
            raise ValueError("cannot search an empty index")
        qvec = self.query_vector(query)
        if not qvec:
            return []
        scored = [(doc_id, self.cosine_similarity(qvec, self.document_vector(doc_id)))
                  for doc_id in self._docs]
        scored = [(d, s) for d, s in scored if s > 0.0]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_k]


CORPUS = {
    "python-intro": "Python is a programming language for scripting and automation",
    "python-data": "Python libraries for data analysis with pandas and numpy",
    "cats": "Cats sleep for long hours and cats love warm sunny spots",
    "dogs": "Dogs need daily walks exercise and training with their owners",
    "cooking": "Cooking rice needs water heat and a covered pot",
    "space": "Rockets carry satellites into orbit around the earth",
}
