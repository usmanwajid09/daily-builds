"""Complement Naive Bayes for text classification.

Complement Naive Bayes (Rennie et al., 2003) estimates, for each class
``c``, the word distribution of the *complement* of ``c`` -- all training
documents that are NOT in class ``c`` -- instead of the distribution of
class ``c`` itself:

    theta_ci = (N_ci + alpha) / (sum_j N_cj + alpha * V)

where ``N_ci`` is the count of word ``i`` in documents outside class
``c``, ``alpha`` is Laplace smoothing and ``V`` is the vocabulary size.
The weight of word ``i`` for class ``c`` is ``w_ci = log(theta_ci)``.
A document ``x`` scores ``sum_i x_i * w_ci`` against every class and
is assigned to the class with the *lowest* score (its words look least
like the complement of that class). A log-prior term is subtracted
from the score when ``fit_prior=True``. Probabilities come from a
softmax over the negated (prior-adjusted) scores. Weights are kept on
the log-probability scale (no per-class magnitude normalisation), so
the softmax probabilities are meaningful. Pure numpy + stdlib.
"""
import re

import numpy as np

CLASSES = ("sports", "technology", "cooking")

# Class-specific keywords: each class owns a disjoint vocabulary, so a
# document's words are strong evidence for its class.
CLASS_WORDS = {
    "sports": (
        "goal", "match", "player", "team", "score", "stadium", "coach",
        "league", "victory", "penalty", "referee", "tournament",
        "championship", "striker", "defender", "ball", "pitch", "fans",
        "season", "training",
    ),
    "technology": (
        "computer", "software", "algorithm", "data", "network", "server",
        "code", "program", "database", "cloud", "security", "processor",
        "memory", "internet", "developer", "application", "system",
        "hardware", "encryption", "python",
    ),
    "cooking": (
        "recipe", "oven", "flavor", "ingredient", "sauce", "chef",
        "kitchen", "bake", "spices", "dinner", "delicious", "bread",
        "soup", "salad", "seasoning", "pan", "grill", "dessert", "taste",
        "chop",
    ),
}

# Neutral filler words shared by all classes (carry no class signal).
FILLER_WORDS = (
    "the", "and", "with", "for", "today", "very", "really", "new",
    "great", "many", "also", "about", "after", "when", "this", "that",
)

_TOKEN_RE = re.compile(r"[a-z]+")


def tokenize(text):
    """Lowercase a document and split it into alphabetic tokens."""
    if not isinstance(text, str):
        raise ValueError("documents must be strings, got %s"
                         % type(text).__name__)
    return _TOKEN_RE.findall(text.lower())


def make_synthetic_corpus(n_train_per_class=30, n_test_per_class=10,
                          seed=42):
    """Build a deterministic synthetic 3-class text corpus.

    Each document mixes 6-10 words from its own class vocabulary with
    2-3 shared filler words. Returns
    ``(train_docs, train_labels, test_docs, test_labels)``.
    """
    if n_train_per_class <= 0 or n_test_per_class <= 0:
        raise ValueError("n_train_per_class and n_test_per_class must be "
                         "positive, got %d and %d"
                         % (n_train_per_class, n_test_per_class))
    rng = np.random.default_rng(seed)

    def _make_docs(n_per_class):
        docs, labels = [], []
        for label in CLASSES:
            words = CLASS_WORDS[label]
            for _ in range(n_per_class):
                n_class = int(rng.integers(6, 11))
                n_filler = int(rng.integers(2, 4))
                tokens = list(rng.choice(words, size=n_class, replace=True))
                tokens += list(rng.choice(FILLER_WORDS, size=n_filler,
                                          replace=True))
                rng.shuffle(tokens)
                docs.append(" ".join(tokens))
                labels.append(label)
        return docs, labels

    train_docs, train_labels = _make_docs(n_train_per_class)
    test_docs, test_labels = _make_docs(n_test_per_class)
    return train_docs, train_labels, test_docs, test_labels


class ComplementNB:
    """Complement Naive Bayes text classifier (multinomial counts)."""

    def __init__(self, alpha=1.0, fit_prior=True, vocabulary=None):
        if isinstance(alpha, bool) or not isinstance(
                alpha, (int, float, np.integer, np.floating)):
            raise ValueError("alpha must be a number, got %r" % (alpha,))
        if alpha <= 0:
            raise ValueError("alpha must be positive, got %r" % (alpha,))
        if not isinstance(fit_prior, bool):
            raise ValueError("fit_prior must be a bool, got %r"
                             % (fit_prior,))
        if vocabulary is not None:
            if isinstance(vocabulary, dict):
                vocab = list(vocabulary.keys())
            else:
                vocab = list(vocabulary)
            if len(vocab) == 0:
                raise ValueError("vocabulary must not be empty")
            if len(set(vocab)) != len(vocab):
                raise ValueError("vocabulary must not contain duplicates")
            vocabulary = vocab
        self.alpha = float(alpha)
        self.fit_prior = fit_prior
        self.vocabulary = vocabulary
        self._fitted = False

    # -- fitting ------------------------------------------------------
    def fit(self, documents, labels, vocabulary=None):
        """Fit on text documents (list of str) or a count matrix.

        Text input: each document is a string (or a list of tokens).
        Count input: a 2D numeric array of shape (n_docs, n_features);
        then ``vocabulary`` (here or in the constructor) is required
        and gives the word for each column.
        """
        labels = list(labels)
        if len(labels) == 0:
            raise ValueError("labels must not be empty")
        if vocabulary is not None:
            if len(vocabulary) == 0:
                raise ValueError("vocabulary must not be empty")
            if len(set(vocabulary)) != len(list(vocabulary)):
                raise ValueError("vocabulary must not contain duplicates")
            self.vocabulary = list(vocabulary)

        if isinstance(documents, np.ndarray) and documents.ndim == 2:
            counts, vocab = self._counts_from_matrix(documents)
        else:
            counts, vocab = self._counts_from_text(documents)

        if counts.shape[0] != len(labels):
            raise ValueError(
                "documents (%d) and labels (%d) must have the same length"
                % (counts.shape[0], len(labels)))
        classes = np.array(sorted(set(labels)))
        if len(classes) < 2:
            raise ValueError("need at least 2 classes, got %d"
                             % len(classes))

        n_classes, n_features = len(classes), counts.shape[1]
        feature_count = np.zeros((n_classes, n_features), dtype=float)
        class_count = np.zeros(n_classes, dtype=float)
        for i, label in enumerate(labels):
            c = int(np.where(classes == label)[0][0])
            feature_count[c] += counts[i]
            class_count[c] += 1

        # Complement counts: words in documents NOT in class c.
        total_counts = feature_count.sum(axis=0, keepdims=True)
        complement_count = total_counts - feature_count
        denom = complement_count.sum(axis=1, keepdims=True) \
            + self.alpha * n_features
        theta = (complement_count + self.alpha) / denom
        # Weights stay on the log-probability scale: no per-class
        # magnitude normalisation, so the softmax in predict_proba is
        # meaningful (the Rennie et al. normalisation divides each
        # class's weights by a different constant, which flattens the
        # scores and the resulting probabilities).
        weights = np.log(theta)

        self.classes_ = classes
        self.vocabulary_ = vocab
        self.vocabulary_index_ = {w: i for i, w in enumerate(vocab)}
        self.n_features_in_ = n_features
        self.feature_count_ = feature_count
        self.complement_count_ = complement_count
        self.feature_log_prob_ = weights
        self.weights_ = weights
        self.class_count_ = class_count
        if self.fit_prior:
            self.class_log_prior_ = np.log(class_count / class_count.sum())
        else:
            self.class_log_prior_ = np.zeros(n_classes)
        self._fitted = True
        return self

    def _counts_from_text(self, documents, require_known=True):
        docs = list(documents)
        if len(docs) == 0:
            raise ValueError("documents must not be empty")
        token_lists = []
        for doc in docs:
            if isinstance(doc, str):
                tokens = tokenize(doc)
            elif isinstance(doc, (list, tuple)):
                tokens = [str(t).lower() for t in doc]
            else:
                raise ValueError("documents must be strings or token lists, "
                                 "got %s" % type(doc).__name__)
            if len(tokens) == 0:
                raise ValueError("documents must not be empty: got an empty "
                                 "document")
            token_lists.append(tokens)
        if self._fitted:
            # Prediction: reuse the fitted vocabulary so unseen words are
            # ignored and column order matches the trained weights.
            vocab = list(self.vocabulary_)
        elif self.vocabulary is not None:
            vocab = list(self.vocabulary)
        else:
            vocab = sorted({tok for tokens in token_lists for tok in tokens})
        index = {w: i for i, w in enumerate(vocab)}
        counts = np.zeros((len(docs), len(vocab)), dtype=float)
        for r, tokens in enumerate(token_lists):
            for tok in tokens:
                j = index.get(tok)
                if j is not None:  # unseen words are ignored
                    counts[r, j] += 1.0
        if require_known and counts.sum() == 0:
            raise ValueError("documents contain no known vocabulary words")
        return counts, vocab

    def _counts_from_matrix(self, matrix):
        matrix = np.asarray(matrix, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("count matrix must be 2D, got shape %s"
                             % (matrix.shape,))
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("count matrix must not be empty")
        if np.any(matrix < 0) or not np.all(np.isfinite(matrix)):
            raise ValueError("count matrix must contain finite "
                             "non-negative counts")
        vocab = self.vocabulary_ if self._fitted else self.vocabulary
        if vocab is None:
            raise ValueError("a vocabulary is required when fitting on a "
                             "count matrix (pass vocabulary=...)")
        if len(vocab) != matrix.shape[1]:
            raise ValueError("vocabulary size (%d) must match the count "
                             "matrix columns (%d)"
                             % (len(vocab), matrix.shape[1]))
        return matrix, list(vocab)

    # -- prediction ---------------------------------------------------
    def _require_fitted(self):
        if not self._fitted:
            raise ValueError("classifier is not fitted yet — call fit() first")

    def _scores(self, documents):
        """Prior-adjusted complement scores; lowest score wins."""
        self._require_fitted()
        if isinstance(documents, np.ndarray) and documents.ndim == 2:
            counts, _ = self._counts_from_matrix(documents)
        else:
            # Unseen words are ignored; a doc of only unseen words gets
            # an all-zero row and falls back to the class priors.
            counts, _ = self._counts_from_text(documents,
                                               require_known=False)
        scores = counts @ self.weights_.T
        scores = scores - self.class_log_prior_
        return scores

    def predict(self, documents):
        """Predict the class label for each document."""
        scores = self._scores(documents)
        return self.classes_[np.argmin(scores, axis=1)]

    def predict_proba(self, documents):
        """Class probabilities; each row sums to 1.

        Softmax over the negated prior-adjusted complement scores, so
        the class with the lowest score gets the highest probability.
        """
        scores = self._scores(documents)
        neg = -scores
        neg = neg - neg.max(axis=1, keepdims=True)
        exp = np.exp(neg)
        return exp / exp.sum(axis=1, keepdims=True)

    def score(self, documents, labels):
        """Mean accuracy on the given documents and labels."""
        preds = self.predict(documents)
        labels = np.asarray(list(labels))
        if len(labels) != len(preds):
            raise ValueError("labels (%d) and documents (%d) must have the "
                             "same length" % (len(labels), len(preds)))
        return float(np.mean(preds == labels))

    @classmethod
    def with_default_data(cls, alpha=1.0):
        """Classifier pre-trained on the built-in synthetic corpus."""
        clf = cls(alpha=alpha)
        train_docs, train_labels, _, _ = make_synthetic_corpus()
        clf.fit(train_docs, train_labels)
        return clf
