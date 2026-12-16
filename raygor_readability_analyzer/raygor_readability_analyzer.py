"""Raygor Estimate Graph readability analyzer, from scratch (approximation).

The Raygor Estimate (Alton Raygor, 1977) is a Fry-style graph that
avoids syllable counting: for 100-word samples it plots the number of
"long words" (6 or more letters, x-axis) against the number of
sentences (y-axis), and the point's band gives a grade level. The
original method averages three 100-word samples and reads the grade
off the printed graph by eye.

Approximation used here: instead of the printed graph, a linear model
fitted to the graph's grade bands estimates the grade,

    grade ~= 0.30 * long_words_per_100 - 0.25 * sentences_per_100 + 4.25

clamped to 1-17. It reproduces the graph's broad bands (more long
words -> harder, more/shorter sentences -> easier) but will differ
from a by-eye graph reading by about a grade near band boundaries.
Averages are computed over the whole text and scaled to 100 words,
which equals the three-sample average for uniform text and also works
for texts shorter than 100 words. Points outside the graph's plotted
range (0-52 long words, 2.5-25 sentences per 100 words) are flagged
with ``in_graph_range=False`` and their grade is an extrapolation.
Standard library only.
"""

import math
import re

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")

LONG_WORD_MIN_LETTERS = 6
GRAPH_LONG_WORD_RANGE = (0, 52)
GRAPH_SENTENCE_RANGE = (2.5, 25)


def tokenize_words(text):
    """Return the alphabetic words in *text* (apostrophes kept inside)."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return _WORD_RE.findall(text)


def split_sentences(text):
    """Split *text* into sentences on '.', '!' and '?'.

    A trailing fragment with no terminal punctuation still counts as one
    sentence, so "Hello world" is one sentence.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return [s.strip() for s in _SENTENCE_RE.findall(text)
            if _WORD_RE.search(s)]


def count_syllables(word):
    """Estimate syllables in one word with a vowel-group heuristic."""
    if not isinstance(word, str):
        raise ValueError("word must be a string")
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        raise ValueError("word must contain at least one letter")
    if len(w) <= 3:
        return 1
    if w.endswith("e") and not re.search(r"[^aeiouy]le$", w):
        w = w[:-1]
    return max(1, len(re.findall(r"[aeiouy]+", w)))


def is_long_word(word):
    """True if *word* has 6+ letters (Raygor "long word"; apostrophes
    do not count as letters)."""
    if not isinstance(word, str):
        raise ValueError("word must be a string")
    letters = re.sub(r"[^A-Za-z]", "", word)
    if not letters:
        raise ValueError("word must contain at least one letter")
    return len(letters) >= LONG_WORD_MIN_LETTERS


def find_long_words(text):
    """Return long words (6+ letters) in *text*, in order, duplicates kept."""
    words, _ = _validate_text(text)
    return [w for w in words if is_long_word(w)]


def _validate_text(text):
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty")
    words = tokenize_words(text)
    if not words:
        raise ValueError("text must contain at least one word")
    sentences = split_sentences(text)
    if not sentences:
        raise ValueError("text must contain at least one sentence")
    return words, sentences


def _validate_non_negative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
    return float(value)


def in_graph_range(long_words_per_100, sentences_per_100):
    """True if the point lies inside the Raygor graph's plotted area."""
    long_words_per_100 = _validate_non_negative(
        long_words_per_100, "long_words_per_100")
    sentences_per_100 = _validate_non_negative(
        sentences_per_100, "sentences_per_100")
    return (GRAPH_LONG_WORD_RANGE[0] <= long_words_per_100
            <= GRAPH_LONG_WORD_RANGE[1]
            and GRAPH_SENTENCE_RANGE[0] <= sentences_per_100
            <= GRAPH_SENTENCE_RANGE[1])


def estimate_raygor_grade(long_words_per_100, sentences_per_100):
    """Approximate Raygor grade (raw, unrounded) from per-100 averages.

    Linear fit to the graph's grade bands; see the module docstring.
    The result is clamped to 1-17.
    """
    long_words_per_100 = _validate_non_negative(
        long_words_per_100, "long_words_per_100")
    sentences_per_100 = _validate_non_negative(
        sentences_per_100, "sentences_per_100")
    if sentences_per_100 == 0:
        raise ValueError("sentences_per_100 must be positive")
    raw = 0.30 * long_words_per_100 - 0.25 * sentences_per_100 + 4.25
    return min(17.0, max(1.0, raw))


def interpret_raygor(grade):
    """Describe a Raygor grade level in plain words."""
    if isinstance(grade, bool) or not isinstance(grade, (int, float)):
        raise ValueError("grade must be a number")
    if not math.isfinite(grade):
        raise ValueError("grade must be finite")
    if grade <= 5:
        return "easy (elementary school)"
    if grade <= 8:
        return "fairly easy (middle school)"
    if grade <= 12:
        return "standard (high school)"
    if grade <= 16:
        return "difficult (college)"
    return "very difficult (college graduate)"


def analyze_text(text):
    """Analyze *text*; return per-100-word averages and Raygor grade estimate."""
    words, sentences = _validate_text(text)
    long_words = find_long_words(text)
    scale = 100.0 / len(words)
    long_per_100 = len(long_words) * scale
    sentences_per_100 = len(sentences) * scale
    grade = estimate_raygor_grade(long_per_100, sentences_per_100)
    return {
        "words": len(words),
        "sentences": len(sentences),
        "long_words": long_words,
        "unique_long_words": sorted({w.lower() for w in long_words}),
        "long_word_count": len(long_words),
        "long_word_ratio": len(long_words) / len(words),
        "long_words_per_100_words": long_per_100,
        "sentences_per_100_words": sentences_per_100,
        "avg_sentence_length": len(words) / len(sentences),
        "in_graph_range": in_graph_range(long_per_100, sentences_per_100),
        "grade_estimate": grade,
        "grade_level": int(round(grade)),
        "interpretation": interpret_raygor(grade),
    }


def raygor_score(text):
    """Return only the Raygor grade estimate (raw) for *text*."""
    return analyze_text(text)["grade_estimate"]
