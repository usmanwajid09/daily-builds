"""Paraphrase detection: TF-IDF cosine + token overlap + word-order features.

Compares two texts and returns a similarity score plus a paraphrase /
not-a-paraphrase decision. Pure Python + numpy; TF-IDF is implemented
by hand (no sklearn).
"""
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text):
    """Lowercase word tokenization. Raises ValueError on non-string input."""
    if not isinstance(text, str):
        raise ValueError("text must be a string, got %s" % type(text).__name__)
    return _TOKEN_RE.findall(text.lower())


def _lcs_length(a, b):
    """Length of the longest common subsequence of two token lists."""
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = prev[j] if prev[j] >= cur[j - 1] else cur[j - 1]
        prev = cur
    return prev[len(b)]


class ParaphraseDetector:
    """Score how likely two texts are paraphrases of each other.

    Combined score = w_tfidf * TF-IDF cosine + w_overlap * Jaccard token
    overlap + w_order * LCS word-order ratio. Weights must sum to 1.
    """

    def __init__(self, threshold=0.40, weights=(0.5, 0.3, 0.2)):
        if not isinstance(threshold, (int, float)) or not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be a number strictly between 0 and 1")
        if len(weights) != 3 or any(w < 0 for w in weights):
            raise ValueError("weights must be three non-negative numbers")
        if abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("weights must sum to 1.0, got %.3f" % sum(weights))
        self.threshold = float(threshold)
        self.weights = tuple(float(w) for w in weights)
        self.idf = {}
        self._fitted = False

    def fit(self, corpus):
        """Learn IDF weights from a list of documents. Returns self."""
        if not isinstance(corpus, (list, tuple)) or len(corpus) == 0:
            raise ValueError("corpus must be a non-empty list of strings")
        for text in corpus:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("every document in the corpus must be a non-empty string")
        n = len(corpus)
        doc_freq = Counter()
        for text in corpus:
            for token in set(tokenize(text)):
                doc_freq[token] += 1
        self.idf = {tok: math.log((1.0 + n) / (1.0 + c)) + 1.0
                    for tok, c in doc_freq.items()}
        self._fitted = True
        return self

    def _tfidf(self, tokens):
        counts = Counter(tokens)
        n = len(tokens)
        # Unseen words get the IDF of a word appearing in 1 of 2 docs.
        default_idf = math.log(3.0 / 2.0) + 1.0
        return {tok: (c / n) * self.idf.get(tok, default_idf)
                for tok, c in counts.items()}

    @staticmethod
    def _cosine(vec_a, vec_b):
        common = set(vec_a) & set(vec_b)
        num = sum(vec_a[t] * vec_b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return num / (norm_a * norm_b)

    def compare(self, text_a, text_b):
        """Compare two texts. Returns a dict of scores and a verdict."""
        tokens_a = tokenize(text_a)
        tokens_b = tokenize(text_b)
        if not tokens_a or not tokens_b:
            raise ValueError("both texts must contain at least one word")
        set_a, set_b = set(tokens_a), set(tokens_b)
        overlap = len(set_a & set_b) / len(set_a | set_b)
        tfidf_cosine = self._cosine(self._tfidf(tokens_a), self._tfidf(tokens_b))
        order = _lcs_length(tokens_a, tokens_b) / min(len(tokens_a), len(tokens_b))
        w_tfidf, w_overlap, w_order = self.weights
        combined = w_tfidf * tfidf_cosine + w_overlap * overlap + w_order * order
        if combined >= self.threshold:
            verdict = "paraphrase"
        elif combined >= 0.25:
            verdict = "possibly related"
        else:
            verdict = "not a paraphrase"
        return {
            "tfidf_cosine": round(tfidf_cosine, 4),
            "token_overlap": round(overlap, 4),
            "word_order": round(order, 4),
            "combined_score": round(combined, 4),
            "is_paraphrase": bool(combined >= self.threshold),
            "verdict": verdict,
        }
