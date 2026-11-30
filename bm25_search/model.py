"""BM25 ranking over a small built-in document corpus.

Implements the classic BM25 (Okapi) scoring function with the usual
defaults ``k1=1.5`` and ``b=0.75``.  Documents are tokenised to
lower-case alphanumeric words; term frequencies and document lengths
are precomputed at index build time.
"""

import math
import re

__all__ = ["BM25Index", "CORPUS", "tokenize"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# (doc_id, text) pairs: a small, varied corpus for the demo and tests.
CORPUS = [
    ("python-intro",
     "Python is a popular programming language used for web development "
     "and data science."),
    ("python-data",
     "Python libraries such as pandas and numpy make data analysis and "
     "machine learning easier in Python."),
    ("cats",
     "Cats are small furry animals that like to sleep in the sun and "
     "chase mice around the house."),
    ("space",
     "The space station orbits the Earth and astronauts study the stars "
     "and planets from space."),
    ("cooking",
     "Cooking rice with vegetables and spices makes a tasty dinner for "
     "the whole family."),
    ("football",
     "Football fans cheer loudly when their team scores a goal in the "
     "final minutes of the match."),
    ("gardening",
     "Gardening in spring means planting seeds, watering the soil and "
     "watching flowers grow in the garden."),
    ("music",
     "Listening to music with a guitar and piano can lift your mood on "
     "a quiet evening at home."),
]


def tokenize(text):
    """Split *text* into lower-case alphanumeric tokens.

    Raises:
        TypeError: if *text* is not a string.
        ValueError: if *text* contains no tokens.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        raise ValueError("text contains no searchable tokens")
    return tokens


class BM25Index:
    """A BM25 index over a fixed list of (doc_id, text) documents."""

    def __init__(self, documents, k1=1.5, b=0.75):
        if not documents:
            raise ValueError("documents must not be empty")
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        self.doc_ids = []
        self.doc_tokens = []
        self.doc_lengths = []
        self.doc_freq = {}
        for doc_id, text in documents:
            if not isinstance(doc_id, str) or not doc_id:
                raise ValueError("each document needs a non-empty string id")
            tokens = tokenize(text)
            self.doc_ids.append(doc_id)
            self.doc_tokens.append(tokens)
            self.doc_lengths.append(len(tokens))
            for term in set(tokens):
                self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
        self.num_docs = len(documents)
        self.avg_len = sum(self.doc_lengths) / self.num_docs

    def _idf(self, term):
        """Inverse document frequency with the standard BM25 smoothing."""
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (self.num_docs - df + 0.5) / (df + 0.5))

    def _score(self, query_terms, doc_index):
        tokens = self.doc_tokens[doc_index]
        length = self.doc_lengths[doc_index]
        score = 0.0
        for term in query_terms:
            tf = tokens.count(term)
            if tf == 0:
                continue
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (
                1 - self.b + self.b * length / self.avg_len
            )
            score += self._idf(term) * numerator / denominator
        return score

    def search(self, query, top_n=3):
        """Rank documents for *query*; return [(doc_id, score), ...].

        Results are sorted by descending score, ties broken by doc id.
        Documents scoring zero are omitted.

        Raises:
            ValueError: if *query* has no tokens or *top_n* < 1.
        """
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        query_terms = tokenize(query)
        scored = []
        for i, doc_id in enumerate(self.doc_ids):
            score = self._score(query_terms, i)
            if score > 0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_n]
