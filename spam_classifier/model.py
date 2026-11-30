"""Naive Bayes spam / ham classifier for short text messages.

A multinomial Naive Bayes classifier with Laplace smoothing, trained
on a small built-in labelled set of SMS-style messages.  Only the
standard library is used.
"""

import math
import re

__all__ = ["SpamClassifier", "TEST_SET", "TRAIN_SET", "tokenize"]

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# (message, label) pairs used for training.
TRAIN_SET = [
    ("Congratulations! You have won a free cash prize, click now to claim",
     "spam"),
    ("Free offer just for you, win a brand new phone today, act now",
     "spam"),
    ("Urgent! Your account will be closed, click the link to verify now",
     "spam"),
    ("You won the lottery! Claim your million dollar prize with this code",
     "spam"),
    ("Limited time offer, buy now and get cash back instantly, free gift",
     "spam"),
    ("Congratulations winner, you have been selected for a free holiday",
     "spam"),
    ("Get rich quick, double your money fast with this secret trick",
     "spam"),
    ("Claim your free voucher now before the offer expires today",
     "spam"),
    ("Are we still meeting for lunch tomorrow at noon?", "ham"),
    ("Please send me the project report before the meeting on Friday",
     "ham"),
    ("Happy birthday! Hope you have a wonderful day with your family",
     "ham"),
    ("Can you pick up some milk and bread on your way home please?",
     "ham"),
    ("The train is delayed, I will be home a little late tonight", "ham"),
    ("Thanks for your help with the homework, see you in class tomorrow",
     "ham"),
    ("Do not forget to bring your notebook to the lecture this morning",
     "ham"),
    ("I really enjoyed the movie last night, we should watch it again",
     "ham"),
]

# Held-out messages, never seen in training.
TEST_SET = [
    ("You have won a free prize, click here to claim your cash now", "spam"),
    ("Free cash gift waiting for you, claim it now before it expires",
     "spam"),
    ("Congratulations, you are our lucky winner, claim your prize today",
     "spam"),
    ("Urgent offer, win a free phone, click the link now", "spam"),
    ("Shall we meet for coffee tomorrow morning before class?", "ham"),
    ("Please bring the report to our meeting on Friday morning", "ham"),
    ("Happy birthday, hope you enjoy your day with family", "ham"),
    ("The bus is late, I will reach home tonight a little late", "ham"),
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


class SpamClassifier:
    """Multinomial Naive Bayes classifier with Laplace smoothing."""

    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self.labels = []
        self._log_prior = {}
        self._log_likelihood = {}
        self._vocab = set()
        self._fitted = False

    def fit(self, messages, labels):
        """Train on parallel lists of messages and labels ('spam'/'ham').

        Raises:
            ValueError: if the inputs are empty, mismatched in length,
                or contain a label other than 'spam' or 'ham'.
        """
        if not messages or not labels:
            raise ValueError("messages and labels must not be empty")
        if len(messages) != len(labels):
            raise ValueError("messages and labels must have the same length")
        for label in labels:
            if label not in ("spam", "ham"):
                raise ValueError(f"unknown label: {label!r} "
                                 "(expected 'spam' or 'ham')")
        counts = {label: 0 for label in ("spam", "ham")}
        word_counts = {label: {} for label in ("spam", "ham")}
        totals = {label: 0 for label in ("spam", "ham")}
        for message, label in zip(messages, labels):
            counts[label] += 1
            for token in tokenize(message):
                self._vocab.add(token)
                word_counts[label][token] = word_counts[label].get(token, 0) + 1
                totals[label] += 1
        vocab_size = len(self._vocab)
        total = len(labels)
        self.labels = sorted(counts)
        self._log_prior = {
            label: math.log(counts[label] / total) for label in self.labels
        }
        self._log_likelihood = {}
        for label in self.labels:
            self._log_likelihood[label] = {}
            for token in self._vocab:
                prob = (word_counts[label].get(token, 0) + self.alpha) / (
                    totals[label] + self.alpha * vocab_size
                )
                self._log_likelihood[label][token] = math.log(prob)
            # Probability mass for a word never seen in this class.
            self._log_likelihood[label][None] = math.log(
                self.alpha / (totals[label] + self.alpha * vocab_size)
            )
        self._fitted = True
        return self

    def _scores(self, text):
        if not self._fitted:
            raise ValueError("classifier has not been fitted yet; call fit()")
        tokens = tokenize(text)
        scores = {}
        for label in self.labels:
            score = self._log_prior[label]
            for token in tokens:
                score += self._log_likelihood[label].get(
                    token, self._log_likelihood[label][None]
                )
            scores[label] = score
        return scores

    def predict(self, text):
        """Return 'spam' or 'ham' for *text*."""
        scores = self._scores(text)
        return max(scores, key=scores.get)

    def predict_proba(self, text):
        """Return {label: probability} for *text* (sums to 1)."""
        scores = self._scores(text)
        top = max(scores.values())
        exps = {label: math.exp(score - top) for label, score in scores.items()}
        total = sum(exps.values())
        return {label: value / total for label, value in exps.items()}

    def accuracy(self, messages, labels):
        """Fraction of *messages* whose predicted label matches *labels*."""
        if not messages or not labels:
            raise ValueError("messages and labels must not be empty")
        if len(messages) != len(labels):
            raise ValueError("messages and labels must have the same length")
        correct = sum(
            self.predict(msg) == label for msg, label in zip(messages, labels)
        )
        return correct / len(labels)


def train_default():
    """Return a SpamClassifier fitted on the built-in TRAIN_SET."""
    clf = SpamClassifier()
    clf.fit([msg for msg, _ in TRAIN_SET], [label for _, label in TRAIN_SET])
    return clf


def evaluate():
    """Accuracy of the default classifier on the held-out TEST_SET."""
    clf = train_default()
    return clf.accuracy(
        [msg for msg, _ in TEST_SET], [label for _, label in TEST_SET]
    )
