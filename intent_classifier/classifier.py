"""Chatbot intent classifier: TF-IDF features + multinomial Naive Bayes.

Both the vectoriser and the classifier are implemented from scratch
with numpy — no scikit-learn. A small built-in training set covers five
intents (``greeting``, ``order_status``, ``refund``, ``hours``,
``goodbye``); the classifier can also be trained on custom examples
via :func:`train`.

TF-IDF uses smoothed inverse document frequency,
``idf(t) = log((N + 1) / (df(t) + 1)) + 1``, and each document vector
is L2-normalised. Multinomial Naive Bayes then models each intent as
a distribution over vocabulary terms with Laplace smoothing
(``alpha=1.0`` by default); prediction picks the intent with the
highest log posterior, and :func:`predict_proba` returns a proper
probability distribution over intents (softmax of the log posteriors).
"""

import math
import re

import numpy as np

__all__ = [
    "INTENTS",
    "TRAINING_DATA",
    "tokenize",
    "TfidfVectorizer",
    "IntentClassifier",
    "train",
    "predict",
    "predict_proba",
]

INTENTS = ("greeting", "order_status", "refund", "hours", "goodbye")

TRAINING_DATA = {
    "greeting": [
        "hello",
        "hi there",
        "hey good morning",
        "good afternoon",
        "hello how are you",
        "hi can you help me",
        "hey there",
        "good evening",
    ],
    "order_status": [
        "where is my order",
        "track my order please",
        "when will my package arrive",
        "what is the status of my order",
        "my delivery is late",
        "has my order shipped yet",
        "where is my package",
        "check my order status",
    ],
    "refund": [
        "i want a refund",
        "how do i get my money back",
        "please refund my purchase",
        "i need to return this item",
        "can i cancel my order and get a refund",
        "this product is broken i want my money back",
        "refund request for my order",
        "how long does a refund take",
    ],
    "hours": [
        "what time do you open",
        "what are your opening hours",
        "when do you close today",
        "are you open on sunday",
        "what are your store hours",
        "is the shop open now",
        "when does the store open tomorrow",
        "what time do you close",
    ],
    "goodbye": [
        "goodbye",
        "bye see you later",
        "thanks that is all",
        "thank you goodbye",
        "that is all for now bye",
        "see you soon",
        "thanks for your help bye",
        "good night",
    ],
}

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text):
    """Lower-case word tokens (letters, digits, apostrophes).

    Raises:
        TypeError: if ``text`` is not a string.
        ValueError: if ``text`` has no word tokens.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        raise ValueError("text must contain at least one word")
    return tokens


class TfidfVectorizer:
    """Fit a vocabulary + IDF weights, then transform texts to TF-IDF rows."""

    def __init__(self):
        self.vocabulary_ = {}
        self.idf_ = None

    def fit(self, texts):
        """Learn the vocabulary and IDF weights from ``texts``."""
        if not texts:
            raise ValueError("texts must not be empty")
        tokenised = [tokenize(text) for text in texts]
        vocab = {}
        doc_freq = np.zeros(0, dtype=np.int64)
        for tokens in tokenised:
            for token in set(tokens):
                if token not in vocab:
                    vocab[token] = len(vocab)
                    doc_freq = np.append(doc_freq, 0)
                doc_freq[vocab[token]] += 1
        n_docs = len(tokenised)
        idf = np.log((n_docs + 1) / (doc_freq + 1)) + 1.0
        self.vocabulary_ = vocab
        self.idf_ = idf
        return self

    def transform(self, texts):
        """Return an L2-normalised TF-IDF matrix (rows = texts)."""
        if self.idf_ is None:
            raise ValueError("vectorizer is not fitted yet; call fit() first")
        if isinstance(texts, str):
            texts = [texts]
        rows = np.zeros((len(texts), len(self.vocabulary_)))
        for i, text in enumerate(texts):
            for token in tokenize(text):
                idx = self.vocabulary_.get(token)
                if idx is not None:
                    rows[i, idx] += 1.0
            rows[i] *= self.idf_
            norm = np.linalg.norm(rows[i])
            if norm > 0:
                rows[i] /= norm
        return rows

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


class IntentClassifier:
    """Multinomial Naive Bayes over TF-IDF features."""

    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        self.alpha = alpha
        self.vectorizer = TfidfVectorizer()
        self.classes_ = []
        self.class_log_prior_ = None
        self.feature_log_prob_ = None

    def fit(self, texts, labels):
        """Train on ``texts`` with matching ``labels`` (intent names)."""
        if len(texts) != len(labels):
            raise ValueError(
                f"texts ({len(texts)}) and labels ({len(labels)}) "
                "must have the same length")
        if not texts:
            raise ValueError("training data must not be empty")
        unknown = sorted({label for label in labels} - set(INTENTS))
        if unknown:
            raise ValueError(f"unknown intent(s): {', '.join(unknown)}")
        X = self.vectorizer.fit_transform(texts)
        self.classes_ = sorted(set(labels))
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        class_count = np.zeros(n_classes)
        feature_count = np.zeros((n_classes, n_features))
        for i, label in enumerate(labels):
            c = self.classes_.index(label)
            class_count[c] += 1
            feature_count[c] += X[i]
        self.class_log_prior_ = np.log(class_count / class_count.sum())
        smoothed = feature_count + self.alpha
        self.feature_log_prob_ = np.log(
            smoothed / smoothed.sum(axis=1, keepdims=True))
        return self

    def _log_posterior(self, text):
        if self.feature_log_prob_ is None:
            raise ValueError("classifier is not fitted yet; call fit() first")
        vector = self.vectorizer.transform(text)[0]
        return self.class_log_prior_ + self.feature_log_prob_ @ vector

    def predict(self, text):
        """Return the most likely intent for ``text``."""
        log_posterior = self._log_posterior(text)
        return self.classes_[int(np.argmax(log_posterior))]

    def predict_proba(self, text):
        """Return ``{intent: probability}`` summing to 1.0."""
        log_posterior = self._log_posterior(text)
        shifted = log_posterior - log_posterior.max()
        probs = np.exp(shifted)
        probs /= probs.sum()
        return {label: float(p)
                for label, p in zip(self.classes_, probs)}

    def score(self, texts, labels):
        """Accuracy of the classifier on labelled ``texts``."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        if not texts:
            raise ValueError("texts must not be empty")
        correct = sum(self.predict(text) == label
                      for text, label in zip(texts, labels))
        return correct / len(texts)


def _flatten_training_data(training_data):
    texts, labels = [], []
    for intent, examples in training_data.items():
        for example in examples:
            texts.append(example)
            labels.append(intent)
    return texts, labels


def train(training_data=None, alpha=1.0):
    """Train a classifier on the built-in data (or ``training_data``).

    ``training_data`` maps intent names to lists of example utterances.
    """
    if training_data is None:
        training_data = TRAINING_DATA
    if not training_data:
        raise ValueError("training_data must not be empty")
    texts, labels = _flatten_training_data(training_data)
    return IntentClassifier(alpha=alpha).fit(texts, labels)


# A ready-to-use classifier trained on the built-in examples.
DEFAULT_CLASSIFIER = train()


def predict(text):
    """Predict the intent of ``text`` with the default classifier."""
    return DEFAULT_CLASSIFIER.predict(text)


def predict_proba(text):
    """Intent probabilities for ``text`` with the default classifier."""
    return DEFAULT_CLASSIFIER.predict_proba(text)
