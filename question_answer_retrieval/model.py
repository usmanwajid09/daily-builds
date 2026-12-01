"""TF-IDF retrieval question answering over a built-in FAQ corpus.

Each FAQ entry (question + answer) is turned into a TF-IDF vector;
a user question is vectorised the same way and ranked against the
entries by cosine similarity. The top-scoring answer is returned
with its score, so the caller can see how confident the match is.
"""

import math
import re
from collections import Counter

import numpy as np

__all__ = ["FAQ_CORPUS", "DEMO_QUESTIONS", "tokenize", "RetrievalQA"]

_TOKEN_RE = re.compile(r"[a-z]+")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "of", "to", "in", "on", "at", "for", "with", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that",
    "i", "you", "he", "she", "we", "they", "my", "your", "his", "her",
    "our", "their", "do", "does", "did", "can", "could", "how", "what",
    "which", "why", "where", "who", "mean", "means", "does",
}

# (faq question, answer) pairs: the retrieval corpus.
FAQ_CORPUS = [
    ("What is Python?",
     "Python is a high-level programming language known for its clear "
     "syntax. It is widely used for web development, data science, "
     "automation, and machine learning."),
    ("How do I install numpy?",
     "Install numpy with pip: run 'pip install numpy' in your terminal. "
     "Then check it works with 'python -c \"import numpy\"'."),
    ("What is machine learning?",
     "Machine learning is a field of artificial intelligence where "
     "models learn patterns from data instead of following fixed rules. "
     "Models are trained on examples and then make predictions on new data."),
    ("How do I train a model?",
     "To train a model, collect labelled data, split it into training "
     "and test sets, pick an algorithm, fit it on the training data, "
     "and evaluate it on the test data."),
    ("What is Git?",
     "Git is a version control system. It tracks changes to your code, "
     "lets you branch and merge work, and makes it easy to collaborate "
     "and roll back mistakes."),
    ("What is a neural network?",
     "A neural network is a machine learning model made of layers of "
     "connected units called neurons. It learns by adjusting weights "
     "during training to reduce prediction errors."),
    ("How do I handle missing data?",
     "Handle missing data by dropping rows with missing values, filling "
     "them with the column mean or median, or using a model that accepts "
     "missing values. Always check how much data is missing first."),
    ("What is overfitting?",
     "Overfitting is when a model memorises the training data instead of "
     "learning general patterns, so it performs well on training data "
     "but poorly on new, unseen data."),
]

DEMO_QUESTIONS = [
    "What is Python used for?",
    "How can I install numpy?",
    "What does overfitting mean?",
]


def tokenize(text, remove_stopwords=True):
    """Split *text* into lower-case alphabetic tokens.

    Raises:
        TypeError: if *text* is not a string.
        ValueError: if *text* has no tokens, or none survive stopword
            removal.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    if not tokens:
        raise ValueError("text contains no searchable tokens")
    return tokens


class RetrievalQA:
    """TF-IDF cosine retrieval over a fixed FAQ corpus."""

    def __init__(self, faqs=None):
        faqs = FAQ_CORPUS if faqs is None else faqs
        if not faqs:
            raise ValueError("faqs must not be empty")
        self.questions = []
        self.answers = []
        docs = []
        for question, answer in faqs:
            if not isinstance(question, str) or not question.strip():
                raise ValueError("each FAQ needs a non-empty question")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("each FAQ needs a non-empty answer")
            self.questions.append(question)
            self.answers.append(answer)
            docs.append(tokenize(question + " " + answer))
        self.num_docs = len(docs)
        # Vocabulary and smoothed IDF: log((N + 1) / (df + 1)) + 1.
        vocab = sorted({tok for doc in docs for tok in doc})
        self._index = {term: i for i, term in enumerate(vocab)}
        doc_freq = Counter()
        for doc in docs:
            for term in set(doc):
                doc_freq[term] += 1
        self._idf = np.array([
            math.log((self.num_docs + 1) / (doc_freq[term] + 1)) + 1.0
            for term in vocab
        ])
        # L2-normalised TF-IDF rows, one per FAQ entry.
        matrix = np.zeros((self.num_docs, len(vocab)))
        for row, doc in enumerate(docs):
            counts = Counter(doc)
            for term, count in counts.items():
                matrix[row, self._index[term]] = (
                    count / len(doc) * self._idf[self._index[term]]
                )
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self._matrix = matrix / norms

    def _vectorize(self, question):
        tokens = tokenize(question)
        vec = np.zeros(len(self._index))
        counts = Counter(tokens)
        for term, count in counts.items():
            if term in self._index:
                vec[self._index[term]] = (
                    count / len(tokens) * self._idf[self._index[term]]
                )
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec
        return vec / norm

    def answer(self, question, top_n=1):
        """Rank FAQ entries for *question*.

        Returns a list of (faq_question, answer, score) tuples sorted
        by descending cosine similarity. Entries scoring zero are
        omitted, so an unrelated question returns an empty list.

        Raises:
            ValueError: if *question* has no searchable tokens or
                *top_n* < 1.
        """
        if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        query_vec = self._vectorize(question)
        scores = self._matrix @ query_vec
        ranked = sorted(
            ((score, i) for i, score in enumerate(scores) if score > 0),
            key=lambda item: (-item[0], item[1]),
        )
        return [
            (self.questions[i], self.answers[i], float(score))
            for score, i in ranked[:top_n]
        ]
