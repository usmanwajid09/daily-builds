"""TextRank extractive summarization (Mihalcea & Tarau, 2004).

Sentences become nodes in a graph; edges are weighted by the cosine
similarity of the sentences' TF-IDF vectors. PageRank is run on that
graph, and the top-k sentences — returned in their original order —
form the summary. Only numpy and the standard library are used.
"""

import math
import re
from collections import Counter

import numpy as np

__all__ = ["SAMPLE_TEXT", "split_sentences", "TextRankSummarizer", "summarize"]

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_TOKEN_RE = re.compile(r"[a-z]+")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "of", "to", "in", "on", "at", "for", "with", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that",
    "these", "those", "i", "you", "he", "she", "we", "they", "my", "your",
    "his", "her", "our", "their", "do", "does", "did", "can", "could",
    "will", "would", "have", "has", "had", "not", "no", "so", "very",
}

SAMPLE_TEXT = (
    "Machine learning is a field of artificial intelligence where "
    "computers learn patterns from data instead of following fixed rules. "
    "A machine learning model is trained on examples and then makes "
    "predictions on new data it has never seen before. "
    "Training data is the foundation of every machine learning system, "
    "because a model can only learn what its training data shows it. "
    "Supervised learning uses labelled examples, so the model learns to "
    "map inputs to the correct outputs. "
    "Unsupervised learning looks for hidden structure in data without "
    "any labels, for example by grouping similar items together. "
    "Overfitting happens when a model memorises its training data instead "
    "of learning general patterns, and then performs poorly on new data. "
    "To detect overfitting, data scientists split their data into "
    "training and test sets and check the model on data it did not train on. "
    "Good machine learning practice also means cleaning the data, "
    "handling missing values, and choosing features that actually matter. "
    "Once a model performs well on test data, it can be deployed so that "
    "real users benefit from its predictions. "
    "Machine learning already powers search engines, recommendations, "
    "and voice assistants, and it keeps improving as more data becomes available."
)


def split_sentences(text):
    """Split *text* into sentences on . ! ? followed by a capital.

    Raises:
        TypeError: if *text* is not a string.
        ValueError: if *text* contains no sentence.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    sentences = [s.strip() for s in _SENTENCE_RE.split(text.strip())]
    sentences = [s for s in sentences if s]
    if not sentences:
        raise ValueError("text contains no sentences")
    return sentences


def _tokenize(sentence):
    tokens = _TOKEN_RE.findall(sentence.lower())
    return [tok for tok in tokens if tok not in STOPWORDS]


class TextRankSummarizer:
    """TextRank summarizer over the sentences of one text."""

    def __init__(self, text, damping=0.85, tol=1e-6, max_iter=100):
        if not 0 < damping < 1:
            raise ValueError("damping must be between 0 and 1")
        if tol <= 0:
            raise ValueError("tol must be positive")
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) \
                or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        self.sentences = split_sentences(text)
        self.num_sentences = len(self.sentences)
        self.damping = damping
        self.tol = tol
        self.max_iter = max_iter
        self.scores = self._pagerank(self._similarity_matrix())

    def _similarity_matrix(self):
        """Cosine similarity of TF-IDF sentence vectors, diagonal 0."""
        docs = [_tokenize(sentence) for sentence in self.sentences]
        vocab = sorted({tok for doc in docs for tok in doc})
        index = {term: i for i, term in enumerate(vocab)}
        n = self.num_sentences
        doc_freq = Counter()
        for doc in docs:
            for term in set(doc):
                doc_freq[term] += 1
        idf = np.array([
            math.log((n + 1) / (doc_freq[term] + 1)) + 1.0 for term in vocab
        ])
        matrix = np.zeros((n, len(vocab)))
        for row, doc in enumerate(docs):
            counts = Counter(doc)
            for term, count in counts.items():
                matrix[row, index[term]] = (
                    count / len(doc) * idf[index[term]]
                )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms
        similarity = matrix @ matrix.T
        np.fill_diagonal(similarity, 0.0)
        return similarity

    def _pagerank(self, similarity):
        """PageRank over the similarity graph; scores sum to 1."""
        n = self.num_sentences
        column_sums = similarity.sum(axis=0)
        # Column-stochastic transition matrix; dangling columns (a
        # sentence similar to nothing) link uniformly to all nodes.
        transition = np.zeros((n, n))
        for j in range(n):
            if column_sums[j] > 0:
                transition[:, j] = similarity[:, j] / column_sums[j]
            else:
                transition[:, j] = 1.0 / n
        scores = np.full(n, 1.0 / n)
        teleport = (1.0 - self.damping) / n
        for _ in range(self.max_iter):
            new_scores = teleport + self.damping * (transition @ scores)
            if np.abs(new_scores - scores).max() < self.tol:
                scores = new_scores
                break
            scores = new_scores
        return scores / scores.sum()

    def ranked_sentences(self):
        """All (sentence, score) pairs, best first."""
        order = np.argsort(-self.scores)
        return [(self.sentences[i], float(self.scores[i])) for i in order]

    def summarize(self, num_sentences=3):
        """Return the top *num_sentences* sentences in original order.

        Raises:
            ValueError: if *num_sentences* < 1.
        """
        if not isinstance(num_sentences, int) \
                or isinstance(num_sentences, bool) or num_sentences < 1:
            raise ValueError("num_sentences must be a positive integer")
        top = np.argsort(-self.scores)[:num_sentences]
        return [self.sentences[i] for i in sorted(top)]


def summarize(text, num_sentences=3):
    """Summarize *text* to its top *num_sentences* sentences."""
    return TextRankSummarizer(text).summarize(num_sentences)
