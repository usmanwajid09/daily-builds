"""Fry Readability Graph analyzer, from scratch (approximation).

The Fry graph (Edward Fry, 1968) plots, for 100-word samples, the
average number of sentences (y-axis) against the average number of
syllables (x-axis); where the point falls gives a grade level from 1
to 17 (college graduate). The original method averages three 100-word
samples and reads the grade off the printed graph by eye.

Approximation used here: instead of the printed graph, a linear model
fitted to the graph's grade bands estimates the grade,

    grade ~= 0.18 * syllables_per_100 - 0.30 * sentences_per_100 - 14.2

clamped to 1-17. It reproduces the graph's broad bands (more syllables
-> harder, more/shorter sentences -> easier) but will differ from a
by-eye graph reading by about a grade near band boundaries. Averages
are computed over the whole text and scaled to 100 words, which equals
the three-sample average for uniform text and also works for texts
shorter than 100 words. Points outside the graph's plotted range
(108-182 syllables, 2.5-25 sentences per 100 words) are flagged with
``in_graph_range=False`` and their grade is an extrapolation.
Standard library only.
"""

import math
import re

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")

GRAPH_SYLLABLE_RANGE = (108, 182)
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
    """Estimate syllables in one word with a vowel-group heuristic.

    Counts groups of consecutive vowels (a e i o u y), dropping a silent
    trailing 'e' unless it follows consonant+'le' ("table", "simple").
    Short words (<= 3 letters) count as one syllable.
    """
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


def _validate_positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def in_graph_range(syllables_per_100, sentences_per_100):
    """True if the point lies inside the Fry graph's plotted area."""
    syllables_per_100 = _validate_positive(
        syllables_per_100, "syllables_per_100")
    sentences_per_100 = _validate_positive(
        sentences_per_100, "sentences_per_100")
    return (GRAPH_SYLLABLE_RANGE[0] <= syllables_per_100
            <= GRAPH_SYLLABLE_RANGE[1]
            and GRAPH_SENTENCE_RANGE[0] <= sentences_per_100
            <= GRAPH_SENTENCE_RANGE[1])


def estimate_fry_grade(syllables_per_100, sentences_per_100):
    """Approximate Fry grade (raw, unrounded) from per-100-word averages.

    Linear fit to the graph's grade bands; see the module docstring.
    The result is clamped to the graph's 1-17 grade range.
    """
    syllables_per_100 = _validate_positive(
        syllables_per_100, "syllables_per_100")
    sentences_per_100 = _validate_positive(
        sentences_per_100, "sentences_per_100")
    raw = 0.18 * syllables_per_100 - 0.30 * sentences_per_100 - 14.2
    return min(17.0, max(1.0, raw))


def interpret_fry(grade):
    """Describe a Fry grade level in plain words."""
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
    """Analyze *text*; return per-100-word averages and Fry grade estimate."""
    words, sentences = _validate_text(text)
    syllables = sum(count_syllables(w) for w in words)
    scale = 100.0 / len(words)
    syllables_per_100 = syllables * scale
    sentences_per_100 = len(sentences) * scale
    grade = estimate_fry_grade(syllables_per_100, sentences_per_100)
    return {
        "words": len(words),
        "sentences": len(sentences),
        "syllables": syllables,
        "syllables_per_100_words": syllables_per_100,
        "sentences_per_100_words": sentences_per_100,
        "avg_sentence_length": len(words) / len(sentences),
        "in_graph_range": in_graph_range(syllables_per_100,
                                         sentences_per_100),
        "grade_estimate": grade,
        "grade_level": int(round(grade)),
        "interpretation": interpret_fry(grade),
    }


def fry_score(text):
    """Return only the Fry grade estimate (raw) for *text*."""
    return analyze_text(text)["grade_estimate"]
