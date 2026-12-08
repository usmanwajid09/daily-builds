"""RAKE (Rapid Automatic Keyword Extraction) from scratch.

Candidate phrases are maximal runs of non-stopwords between punctuation
or stopwords. Each word gets score ``(degree + frequency) / frequency``
where degree counts co-occurrences with other words in its phrases.
A phrase score is the sum of its word scores.
"""
from __future__ import annotations

import re
from collections import Counter

DEFAULT_STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself me more most my of off on once
only or other our ours out over own same she should so some such than that
the their theirs them themselves then there these they this those through to
too under until up very was we were what when where which while who whom why
will with would you your yours yourself
""".split())

_WORD = re.compile(r"[a-z0-9][a-z0-9'-]*")
_SENTENCE_SPLIT = re.compile(r"[.!?;:,\n()\[\]{}]+")


def _validate_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty")


def candidate_phrases(text, stopwords=None, min_phrase_words=1, max_phrase_words=None):
    """Return candidate phrases (lists of words) found in *text*."""
    _validate_text(text)
    if not isinstance(min_phrase_words, int) or isinstance(min_phrase_words, bool) or min_phrase_words < 1:
        raise ValueError("min_phrase_words must be a positive integer")
    if max_phrase_words is not None and (
        not isinstance(max_phrase_words, int) or isinstance(max_phrase_words, bool)
        or max_phrase_words < min_phrase_words
    ):
        raise ValueError("max_phrase_words must be an integer >= min_phrase_words")
    stops = DEFAULT_STOPWORDS if stopwords is None else stopwords
    if isinstance(stops, str) or not hasattr(stops, "__iter__"):
        raise TypeError("stopwords must be an iterable of strings")
    stops = {str(s).lower() for s in stops}
    phrases = []
    for sentence in _SENTENCE_SPLIT.split(text.lower()):
        current = []
        for word in _WORD.findall(sentence):
            word = word.strip("'-")
            if not word or word in stops:
                if current:
                    phrases.append(current)
                    current = []
            else:
                current.append(word)
        if current:
            phrases.append(current)
    return [p for p in phrases
            if len(p) >= min_phrase_words
            and (max_phrase_words is None or len(p) <= max_phrase_words)]


def word_scores(phrases):
    """Return ``{word: (degree + frequency) / frequency}`` for phrases."""
    if isinstance(phrases, (str, bytes)) or not hasattr(phrases, "__iter__"):
        raise TypeError("phrases must be an iterable of word sequences")
    phrases = [list(p) for p in phrases]
    if not phrases or any(not p for p in phrases):
        raise ValueError("phrases must contain at least one non-empty phrase")
    freq, degree = Counter(), Counter()
    for phrase in phrases:
        for word in phrase:
            if not isinstance(word, str) or not word:
                raise ValueError("phrase words must be non-empty strings")
            freq[word] += 1
            degree[word] += len(phrase) - 1
    return {w: (degree[w] + freq[w]) / freq[w] for w in freq}


class RakeKeywordExtractor:
    """Extract ranked keyword phrases from a document."""

    def __init__(self, stopwords=None, min_phrase_words=1, max_phrase_words=None):
        # Validate eagerly via a probe call's parameter checks.
        candidate_phrases("probe text", stopwords, min_phrase_words, max_phrase_words)
        self.stopwords = stopwords
        self.min_phrase_words = min_phrase_words
        self.max_phrase_words = max_phrase_words

    def extract(self, text, top_k=10):
        """Return up to *top_k* ``(phrase, score)`` pairs, best first."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        phrases = candidate_phrases(text, self.stopwords,
                                    self.min_phrase_words, self.max_phrase_words)
        if not phrases:
            return []
        scores = word_scores(phrases)
        ranked = {}
        for phrase in phrases:
            key = " ".join(phrase)
            ranked[key] = sum(scores[w] for w in phrase)
        return sorted(ranked.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]


def extract_keywords(text, top_k=10, stopwords=None):
    """Convenience wrapper around :class:`RakeKeywordExtractor`."""
    return RakeKeywordExtractor(stopwords=stopwords).extract(text, top_k=top_k)
