"""Interpolated Kneser-Ney bigram language model, from scratch.

For context ``u`` and word ``w`` with absolute discount ``D``::

    P(w | u) = max(c(u,w) - D, 0) / c(u)  +  lambda(u) * P_cont(w)
    lambda(u) = D * N1+(u .) / c(u)
    P_cont(w) = N1+(. w) / N1+(. .)

where ``N1+(u .)`` is the number of distinct words following ``u``,
``N1+(. w)`` the number of distinct words preceding ``w``, and
``N1+(. .)`` the number of distinct bigrams. Sentences are padded
with ``<s>`` / ``</s>``. An unseen context falls back to ``P_cont``;
an out-of-vocabulary word has probability 0.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

START, END = "<s>", "</s>"
_TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(sentence):
    """Lowercase word tokens of a sentence string."""
    if not isinstance(sentence, str):
        raise TypeError("sentence must be a string")
    tokens = _TOKEN.findall(sentence.lower())
    if not tokens:
        raise ValueError("sentence contains no word tokens")
    return tokens


def _as_tokens(sentence):
    if isinstance(sentence, str):
        return tokenize(sentence)
    if hasattr(sentence, "__iter__"):
        tokens = list(sentence)
        if not tokens or any(not isinstance(t, str) or not t for t in tokens):
            raise ValueError("token sequence must contain non-empty strings")
        return [t.lower() for t in tokens]
    raise TypeError("sentence must be a string or a sequence of tokens")


class KneserNeyBigram:
    """Interpolated Kneser-Ney bigram model trained on sentences."""

    def __init__(self, sentences=None, discount=0.75):
        if not isinstance(discount, (int, float)) or isinstance(discount, bool) \
                or not 0.0 <= discount < 1.0:
            raise ValueError("discount must satisfy 0 <= discount < 1")
        self.discount = float(discount)
        self.bigram_counts = Counter()
        self.context_counts = Counter()
        self._successors = defaultdict(set)    # u -> {w}
        self._predecessors = defaultdict(set)  # w -> {u}
        self.vocabulary = set()
        if sentences is not None:
            self.train(sentences)

    def train(self, sentences):
        """Train (or continue training) on strings/token sequences."""
        if isinstance(sentences, (str, bytes)) or not hasattr(sentences, "__iter__"):
            raise TypeError("sentences must be an iterable of sentences")
        sentences = list(sentences)
        if not sentences:
            raise ValueError("sentences must not be empty")
        for sentence in sentences:
            tokens = [START] + _as_tokens(sentence) + [END]
            self.vocabulary.update(tokens)
            for u, w in zip(tokens, tokens[1:]):
                self.bigram_counts[(u, w)] += 1
                self.context_counts[u] += 1
                self._successors[u].add(w)
                self._predecessors[w].add(u)
        return self

    @property
    def _trained(self):
        return bool(self.bigram_counts)

    def continuation_probability(self, word):
        """P_cont(word): share of distinct bigrams ending in *word*."""
        if not self._trained:
            raise ValueError("model is not trained")
        if not isinstance(word, str) or not word:
            raise ValueError("word must be a non-empty string")
        return len(self._predecessors.get(word.lower(), ())) / len(self.bigram_counts)

    def probability(self, word, context):
        """P(word | context) under interpolated Kneser-Ney."""
        if not self._trained:
            raise ValueError("model is not trained")
        for value, name in ((word, "word"), (context, "context")):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a non-empty string")
        word, context = word.lower(), context.lower()
        if word not in self.vocabulary or word == START:
            return 0.0
        p_cont = self.continuation_probability(word)
        count_context = self.context_counts.get(context, 0)
        if count_context == 0:
            return p_cont
        discounted = max(self.bigram_counts.get((context, word), 0) - self.discount, 0.0)
        lam = self.discount * len(self._successors[context]) / count_context
        return discounted / count_context + lam * p_cont

    def distribution(self, context):
        """Full ``{word: P(word | context)}`` over predictable words."""
        if not self._trained:
            raise ValueError("model is not trained")
        return {w: self.probability(w, context)
                for w in sorted(self.vocabulary - {START})}

    def sentence_log_probability(self, sentence):
        """Log probability of a sentence including the ``</s>`` token."""
        tokens = [START] + _as_tokens(sentence) + [END]
        total = 0.0
        for u, w in zip(tokens, tokens[1:]):
            p = self.probability(w, u)
            if p == 0.0:
                return float("-inf")
            total += math.log(p)
        return total

    def perplexity(self, sentences):
        """Perplexity over sentences (``inf`` if any word is OOV)."""
        if isinstance(sentences, (str, bytes)) or not hasattr(sentences, "__iter__"):
            raise TypeError("sentences must be an iterable of sentences")
        sentences = list(sentences)
        if not sentences:
            raise ValueError("sentences must not be empty")
        total_log, total_tokens = 0.0, 0
        for sentence in sentences:
            total_log += self.sentence_log_probability(sentence)
            total_tokens += len(_as_tokens(sentence)) + 1  # + </s>
        if total_log == float("-inf"):
            return float("inf")
        return math.exp(-total_log / total_tokens)

    def generate(self, start=START, max_tokens=20):
        """Greedily generate tokens after *start* until ``</s>``.

        Returns the generated words (excluding start and ``</s>``).
        Ties break alphabetically, so generation is deterministic.
        """
        if not self._trained:
            raise ValueError("model is not trained")
        if not isinstance(start, str) or not start:
            raise ValueError("start must be a non-empty string")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        context, output = start.lower(), []
        for _ in range(max_tokens):
            dist = self.distribution(context)
            word = max(dist, key=lambda w: (dist[w], _neg_str(w)))
            if word == END:
                break
            output.append(word)
            context = word
        return output


def _neg_str(word):
    # Sort key helper: prefer alphabetically smaller word on ties.
    return tuple(-ord(c) for c in word)


CORPUS = [
    "the cat sat on the mat",
    "the dog sat on the rug",
    "the cat chased the dog",
    "a cat slept on the mat",
    "the dog barked at the cat",
    "a dog slept on the rug",
]
