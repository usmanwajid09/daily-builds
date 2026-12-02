"""Toxicity classifier: hand-written multinomial Naive Bayes + lexicon flags.

Labels a comment "toxic" or "non-toxic", reports a severity score
(toxic probability) and per-category flags for insult, profanity and
threat based on a built-in lexicon. Pure Python + numpy, no sklearn.
"""
import math
import re
from collections import Counter

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9']+")

LABELS = ("non-toxic", "toxic")

LEXICON = {
    "insult": {"idiot", "stupid", "dumb", "moron", "fool", "loser", "pathetic",
               "clown", "ugly", "freak", "useless", "disgusting", "pig", "hate"},
    "profanity": {"damn", "hell", "crap", "shit", "fuck", "bitch", "ass",
                  "bastard", "sucks"},
    "threat": {"kill", "hurt", "attack", "destroy", "beat", "harm", "die",
               "punch", "stab", "threaten"},
}

# Small built-in labelled corpus so the classifier works out of the box.
DEFAULT_TRAIN_DATA = [
    ("you are a stupid idiot", "toxic"),
    ("shut up you dumb fool", "toxic"),
    ("i hate you loser", "toxic"),
    ("this is the worst thing ever you moron", "toxic"),
    ("go away you ugly clown", "toxic"),
    ("i will kill you", "toxic"),
    ("you are pathetic and useless", "toxic"),
    ("damn this sucks you idiot", "toxic"),
    ("nobody likes you freak", "toxic"),
    ("i hope you die", "toxic"),
    ("what a dumb idea moron", "toxic"),
    ("you are a disgusting pig", "toxic"),
    ("thank you for the great help", "non-toxic"),
    ("i love this wonderful day", "non-toxic"),
    ("great work on the project team", "non-toxic"),
    ("happy birthday have a lovely day", "non-toxic"),
    ("the weather is nice today", "non-toxic"),
    ("please send me the report when ready", "non-toxic"),
    ("congratulations on your success", "non-toxic"),
    ("this book is very interesting", "non-toxic"),
    ("good morning everyone", "non-toxic"),
    ("i appreciate your kind support", "non-toxic"),
    ("let us meet tomorrow for coffee", "non-toxic"),
    ("the meeting went really well", "non-toxic"),
]


def tokenize(text):
    """Lowercase word tokenization. Raises ValueError on non-string input."""
    if not isinstance(text, str):
        raise ValueError("text must be a string, got %s" % type(text).__name__)
    return _TOKEN_RE.findall(text.lower())


class ToxicityClassifier:
    """Multinomial Naive Bayes (Laplace smoothing) + lexicon category flags."""

    def __init__(self, alpha=1.0):
        if not isinstance(alpha, (int, float)) or alpha <= 0:
            raise ValueError("alpha must be a positive number")
        self.alpha = float(alpha)
        self._fitted = False

    def fit(self, texts, labels):
        """Train on parallel lists of texts and 'toxic'/'non-toxic' labels."""
        if not isinstance(texts, (list, tuple)) or len(texts) == 0:
            raise ValueError("texts must be a non-empty list of strings")
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length "
                             "(%d vs %d)" % (len(texts), len(labels)))
        for label in labels:
            if label not in LABELS:
                raise ValueError("labels must be 'toxic' or 'non-toxic', "
                                 "got %r" % (label,))
        tokenized = []
        for text in texts:
            tokens = tokenize(text)
            if not tokens:
                raise ValueError("every training text must contain at least one word")
            tokenized.append(tokens)
        vocab = sorted({tok for tokens in tokenized for tok in tokens})
        self.vocab_ = vocab
        self._index = {tok: i for i, tok in enumerate(vocab)}
        n_classes, n_vocab = len(LABELS), len(vocab)
        counts = np.zeros((n_classes, n_vocab), dtype=float)
        class_doc_counts = np.zeros(n_classes, dtype=float)
        for tokens, label in zip(tokenized, labels):
            ci = LABELS.index(label)
            class_doc_counts[ci] += 1
            for tok in tokens:
                counts[ci, self._index[tok]] += 1
        self.log_prior_ = np.log(class_doc_counts / class_doc_counts.sum())
        totals = counts.sum(axis=1, keepdims=True)
        self.log_likelihood_ = np.log(
            (counts + self.alpha) / (totals + self.alpha * n_vocab))
        self._fitted = True
        return self

    @classmethod
    def with_default_data(cls, alpha=1.0):
        """Classifier pre-trained on the built-in labelled corpus."""
        clf = cls(alpha=alpha)
        texts, labels = zip(*DEFAULT_TRAIN_DATA)
        clf.fit(list(texts), list(labels))
        return clf

    def _require_fitted(self):
        if not self._fitted:
            raise ValueError("classifier is not fitted yet — call fit() first")

    def predict_proba(self, text):
        """Return {'non-toxic': p, 'toxic': p} for one comment."""
        self._require_fitted()
        tokens = tokenize(text)
        if not tokens:
            raise ValueError("text must contain at least one word")
        vec = np.zeros(len(self.vocab_), dtype=float)
        for tok in tokens:
            if tok in self._index:
                vec[self._index[tok]] += 1
        log_post = self.log_prior_ + vec @ self.log_likelihood_.T
        shifted = log_post - log_post.max()
        probs = np.exp(shifted) / np.exp(shifted).sum()
        return {label: float(p) for label, p in zip(LABELS, probs)}

    def predict(self, text):
        """Classify one comment. Returns label, severity and category flags."""
        probs = self.predict_proba(text)
        toxic_prob = probs["toxic"]
        label = "toxic" if toxic_prob >= 0.5 else "non-toxic"
        tokens = set(tokenize(text))
        categories = {}
        matched = []
        for category, words in LEXICON.items():
            hits = sorted(tokens & words)
            categories[category] = len(hits) > 0
            matched.extend(hits)
        return {
            "text": text,
            "label": label,
            "toxic_probability": round(toxic_prob, 4),
            "severity": round(toxic_prob, 4),
            "categories": categories,
            "matched_words": sorted(set(matched)),
        }
