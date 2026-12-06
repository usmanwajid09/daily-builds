"""Character-level n-gram language model with add-k smoothing.

Unlike a word-level model, this model predicts the *next character*
given the previous ``n - 1`` characters, so it learns spelling,
word shapes and punctuation directly from raw text.  Probabilities
use add-k (Lidstone) smoothing, so no character ever gets probability
zero.  The model can score text (log probability / perplexity) and
sample brand-new character sequences.
"""

import math
import random

START = "\x02"  # start-of-text padding character
END = "\x03"  # end-of-text character


class CharNGramLM:
    """Character n-gram language model with add-k smoothing."""

    def __init__(self, n=3, k=0.1):
        if not isinstance(n, int) or isinstance(n, bool):
            raise TypeError("n must be an integer")
        if n < 1:
            raise ValueError("n must be >= 1")
        if not isinstance(k, (int, float)) or isinstance(k, bool):
            raise TypeError("k must be a number")
        if k <= 0:
            raise ValueError("k (smoothing) must be > 0")
        self.n = n
        self.k = float(k)
        self.counts = {}  # (context, char) -> count
        self.context_counts = {}  # context -> total count
        self.vocab = set()
        self._fitted = False

    # -- fitting -------------------------------------------------------
    def fit(self, text):
        """Train on ``text`` (a string). Returns self for chaining."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            raise ValueError("text must not be empty")
        padded = START * (self.n - 1) + text + END
        self.vocab = set(padded)
        self.counts = {}
        self.context_counts = {}
        for i in range(len(padded) - self.n + 1):
            context = padded[i:i + self.n - 1]
            char = padded[i + self.n - 1]
            self.counts[(context, char)] = self.counts.get((context, char), 0) + 1
            self.context_counts[context] = self.context_counts.get(context, 0) + 1
        self._fitted = True
        return self

    # -- probabilities -------------------------------------------------
    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("model has not been fitted yet -- call fit() first")

    def prob(self, context, char):
        """P(char | context) with add-k smoothing.

        ``context`` is a string of up to ``n - 1`` characters; only the
        last ``n - 1`` are used.  Unseen characters still get a small
        non-zero probability.
        """
        self._check_fitted()
        if not isinstance(context, str):
            raise TypeError("context must be a string")
        if not isinstance(char, str) or len(char) != 1:
            raise ValueError("char must be a single character")
        context = context[-(self.n - 1):] if self.n > 1 else ""
        count = self.counts.get((context, char), 0)
        total = self.context_counts.get(context, 0)
        if total == 0 and context:
            # Back off to a shorter context (weight 0.4) instead of
            # returning a flat uniform distribution for unseen context.
            return 0.4 * self.prob(context[1:], char)
        vocab_size = len(self.vocab)
        return (count + self.k) / (total + self.k * vocab_size)

    def log_prob(self, text):
        """Log probability (natural log) of ``text`` under the model."""
        self._check_fitted()
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            raise ValueError("text must not be empty")
        padded = START * (self.n - 1) + text + END
        total = 0.0
        for i in range(len(padded) - self.n + 1):
            context = padded[i:i + self.n - 1]
            total += math.log(self.prob(context, padded[i + self.n - 1]))
        return total

    def perplexity(self, text):
        """Perplexity of ``text``: exp(-average log probability per char).

        Lower is better; 1.0 would mean the model predicts every
        character with certainty.
        """
        self._check_fitted()
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not text:
            raise ValueError("text must not be empty")
        padded = START * (self.n - 1) + text + END
        n_chars = len(padded) - self.n + 1
        return math.exp(-self.log_prob(text) / n_chars)

    # -- sampling ------------------------------------------------------
    def sample(self, length, seed=None, start=""):
        """Sample ``length`` characters from the model.

        ``start`` primes the context (and is included in the returned
        text); sampling stops early if the end-of-text character is
        drawn.
        """
        self._check_fitted()
        if not isinstance(length, int) or isinstance(length, bool):
            raise TypeError("length must be an integer")
        if length < 0:
            raise ValueError("length must be >= 0")
        if not isinstance(start, str):
            raise TypeError("start must be a string")
        rng = random.Random(seed)
        context = (START * (self.n - 1) + start)[-(self.n - 1):] if self.n > 1 else ""
        out = list(start)
        # Never sample the start-of-text marker itself.
        chars = sorted(self.vocab - {START})
        for _ in range(length):
            weights = [self.prob(context, ch) for ch in chars]
            chosen = rng.choices(chars, weights=weights, k=1)[0]
            if chosen == END:
                break
            out.append(chosen)
            context = (context + chosen)[-(self.n - 1):] if self.n > 1 else ""
        return "".join(out)

    @property
    def is_fitted(self):
        return self._fitted

    @property
    def vocab_size(self):
        return len(self.vocab)
