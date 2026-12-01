"""Word frequency analysis: tokenise, count, rank, and check Zipf's law.

Counts word frequencies in a text (optionally after stopword removal),
reports the most frequent words, the hapax legomena (words occurring
exactly once), and fits Zipf's law — frequency ~ 1 / rank — with a
log-log linear regression of log(frequency) on log(rank).
"""

import re
from collections import Counter

import numpy as np

__all__ = ["STOPWORDS", "SAMPLE_TEXT", "tokenize", "WordFrequencyAnalyzer"]

_TOKEN_RE = re.compile(r"[a-z]+")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "while", "of", "to", "in", "on", "at", "for", "with", "by", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "it", "its",
    "this", "that", "these", "those", "i", "you", "he", "she", "we", "they",
    "my", "your", "his", "her", "our", "their", "not", "no", "so", "very",
    "can", "could", "will", "would", "do", "does", "did", "have", "has",
    "had", "am", "an",
}

SAMPLE_TEXT = (
    "The Python programming language is popular for data science and "
    "machine learning. Python developers use Python libraries for data "
    "analysis, and data scientists use Python every day. Machine learning "
    "with Python makes data analysis faster, and Python code is easy to "
    "read and easy to learn. Data science teams love Python because "
    "Python code is clear, and clear code helps teams ship data products "
    "faster. Learning Python opens the door to data science, machine "
    "learning, and building useful software."
)


def tokenize(text, remove_stopwords=False):
    """Split *text* into lower-case alphabetic tokens.

    Raises:
        TypeError: if *text* is not a string.
        ValueError: if *text* contains no tokens, or none survive
            stopword removal.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        raise ValueError("text contains no words")
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    if not tokens:
        raise ValueError("no tokens left after stopword removal")
    return tokens


class WordFrequencyAnalyzer:
    """Frequency statistics for one text."""

    def __init__(self, text, remove_stopwords=True):
        self.tokens = tokenize(text, remove_stopwords=remove_stopwords)
        self.counts = Counter(self.tokens)
        self.total_tokens = len(self.tokens)
        self.unique_tokens = len(self.counts)
        # Most common first; ties keep first-appearance order.
        self._ranked = self.counts.most_common()

    def most_common(self, n=10):
        """Return the *n* most frequent (word, count) pairs."""
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be a positive integer")
        return self._ranked[:n]

    def frequency(self, word):
        """How many times *word* occurs (0 if absent)."""
        if not isinstance(word, str):
            raise TypeError("word must be a string")
        return self.counts.get(word.lower(), 0)

    def rank_of(self, word):
        """1-based frequency rank of *word*, or None if absent."""
        if not isinstance(word, str):
            raise TypeError("word must be a string")
        for rank, (word_, _count) in enumerate(self._ranked, 1):
            if word_ == word.lower():
                return rank
        return None

    def hapax_legomena(self):
        """Words occurring exactly once, sorted alphabetically."""
        return sorted(word for word, count in self.counts.items() if count == 1)

    def hapax_count(self):
        """Number of words occurring exactly once."""
        return len(self.hapax_legomena())

    def zipf_fit(self):
        """Log-log regression of log(frequency) on log(rank).

        Zipf's law predicts a slope near -1. Returns a dict with the
        slope, intercept, Pearson correlation and R-squared.

        Raises:
            ValueError: if fewer than 3 distinct words are present.
        """
        if self.unique_tokens < 3:
            raise ValueError("need at least 3 distinct words for a Zipf fit")
        freqs = np.array([count for _word, count in self._ranked], dtype=float)
        ranks = np.arange(1, len(freqs) + 1, dtype=float)
        log_rank = np.log(ranks)
        log_freq = np.log(freqs)
        slope, intercept = np.polyfit(log_rank, log_freq, 1)
        correlation = float(np.corrcoef(log_rank, log_freq)[0, 1])
        return {
            "slope": float(slope),
            "intercept": float(intercept),
            "correlation": correlation,
            "r_squared": correlation ** 2,
        }
