"""Cross-entropy and perplexity of text under a bigram model.

A bigram language model estimates P(word | previous word) from a
training corpus with add-alpha (Lidstone) smoothing. The
cross-entropy of evaluation text under the model is the average
surprise per token, in bits:

    H = -(1/N) * sum_i log2 P(w_i | w_{i-1})

Perplexity is 2**H: roughly, how many equally-likely words the model
is choosing between at each step. Lower is better; text from the
same distribution as the training corpus scores far lower than
unrelated text.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

START = "<s>"
_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text):
    """Lowercase alphanumeric tokenisation (apostrophes kept)."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    return _TOKEN_RE.findall(text.lower())


def _as_tokens(value, name):
    if isinstance(value, str):
        return tokenize(value)
    if hasattr(value, "__iter__"):
        tokens = list(value)
        for tok in tokens:
            if not isinstance(tok, str):
                raise TypeError(f"{name} tokens must be strings")
        return [tok.lower() for tok in tokens]
    raise TypeError(f"{name} must be a string or an iterable of tokens")


class BigramModel:
    """Add-alpha smoothed bigram language model.

    ``alpha=1`` is Laplace smoothing; ``alpha=0`` is raw maximum
    likelihood (unseen bigrams then have probability 0 and any text
    containing one has infinite cross-entropy).
    """

    def __init__(self, alpha=1.0):
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
            raise TypeError("alpha must be a number")
        if alpha < 0 or not math.isfinite(alpha):
            raise ValueError("alpha must be a finite number >= 0")
        self.alpha = float(alpha)
        self.vocab = set()
        self.bigram_counts = defaultdict(Counter)
        self.context_counts = Counter()
        self.trained = False

    def train(self, corpus):
        """Train on a string or token list. Returns self (chainable)."""
        tokens = _as_tokens(corpus, "corpus")
        if not tokens:
            raise ValueError("training corpus must contain at least one token")
        sequence = [START] + tokens
        self.vocab.update(tokens)
        for prev, word in zip(sequence, sequence[1:]):
            self.bigram_counts[prev][word] += 1
            self.context_counts[prev] += 1
        self.trained = True
        return self

    @property
    def vocab_size(self):
        return len(self.vocab)

    def probability(self, prev, word):
        """Smoothed P(word | prev). Unknown prev falls back to uniform."""
        if not self.trained:
            raise ValueError("model has not been trained yet")
        if not isinstance(prev, str) or not isinstance(word, str):
            raise TypeError("prev and word must be strings")
        prev, word = prev.lower(), word.lower()
        vocab = self.vocab_size
        if self.context_counts.get(prev, 0) == 0:
            # Unseen context: smoothing gives alpha/(alpha*V) = 1/V
            # (with alpha=0 there is no information at all -> 0).
            return 1.0 / vocab if self.alpha > 0 else 0.0
        numerator = self.bigram_counts[prev].get(word, 0) + self.alpha
        denominator = self.context_counts[prev] + self.alpha * vocab
        return numerator / denominator

    def log_probability(self, text):
        """Total log2 probability of the text (first token given <s>)."""
        tokens = _as_tokens(text, "text")
        if not tokens:
            raise ValueError("text must contain at least one token")
        total = 0.0
        prev = START
        for word in tokens:
            prob = self.probability(prev, word)
            if prob == 0.0:
                return -math.inf
            total += math.log2(prob)
            prev = word
        return total

    def cross_entropy(self, text):
        """Average bits per token of ``text`` under this model."""
        tokens = _as_tokens(text, "text")
        if not tokens:
            raise ValueError("text must contain at least one token")
        return -self.log_probability(tokens) / len(tokens)

    def perplexity(self, text):
        """Perplexity 2**cross_entropy; >= 1, lower is better."""
        entropy = self.cross_entropy(text)
        return math.inf if math.isinf(entropy) else 2.0 ** entropy


def compare_corpora(corpus_a, corpus_b, eval_text, alpha=1.0):
    """Train one model per corpus; compare them on ``eval_text``.

    Returns ``{"a": {"cross_entropy": ..., "perplexity": ...},
    "b": {...}, "better": "a"|"b"|"tie"}``.
    """
    model_a = BigramModel(alpha=alpha).train(corpus_a)
    model_b = BigramModel(alpha=alpha).train(corpus_b)
    result = {}
    for label, model in (("a", model_a), ("b", model_b)):
        result[label] = {
            "cross_entropy": model.cross_entropy(eval_text),
            "perplexity": model.perplexity(eval_text),
        }
    entropy_a = result["a"]["cross_entropy"]
    entropy_b = result["b"]["cross_entropy"]
    result["better"] = ("tie" if entropy_a == entropy_b
                        else "a" if entropy_a < entropy_b else "b")
    return result
