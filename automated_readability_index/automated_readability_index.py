"""Automated Readability Index (ARI) analyzer, from scratch.

ARI (Senter & Smith, 1967) estimates a US school grade level from
character counts rather than syllables, which makes it easy to compute:

    ARI = 4.71 * (characters / words) + 0.5 * (words / sentences) - 21.43

Characters are letters and digits (spaces and punctuation excluded).
The raw score is rounded up to a grade level; scores below 1 are
reported as grade 1. Standard library only.
"""

import math
import re

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")

# grade -> (typical age range, reading level description)
_GRADE_TABLE = {
    1: ("5-6", "Kindergarten"),
    2: ("6-7", "First/Second Grade"),
    3: ("7-8", "Third Grade"),
    4: ("8-9", "Fourth Grade"),
    5: ("9-10", "Fifth Grade"),
    6: ("10-11", "Sixth Grade"),
    7: ("11-12", "Seventh Grade"),
    8: ("12-13", "Eighth Grade"),
    9: ("13-14", "Ninth Grade"),
    10: ("14-15", "Tenth Grade"),
    11: ("15-16", "Eleventh Grade"),
    12: ("16-17", "Twelfth Grade"),
    13: ("17-18", "College student"),
    14: ("18-22", "Professor"),
}


def tokenize_words(text):
    """Return the words (and numbers) in *text*."""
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


def count_characters(text):
    """Count letters and digits in *text* (ARI's character count)."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return sum(1 for ch in text if ch.isalnum())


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


def _validate_number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def ari_from_counts(characters, words, sentences):
    """Compute the raw ARI score from pre-counted totals."""
    for name, value in (("characters", characters), ("words", words),
                        ("sentences", sentences)):
        value = _validate_number(value, name)
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    return 4.71 * (characters / words) + 0.5 * (words / sentences) - 21.43


def interpret_ari(score):
    """Map a raw ARI score to grade level, age range and reading level.

    The score is rounded up (a score of 8.1 needs grade 9) and clamped
    to the published 1-14 table.
    """
    score = _validate_number(score, "ARI score")
    grade = min(14, max(1, math.ceil(score)))
    age_range, level = _GRADE_TABLE[grade]
    return {"grade_level": grade, "age_range": age_range,
            "reading_level": level,
            "interpretation": f"Grade {grade} (age {age_range}, {level})"}


def analyze_text(text):
    """Analyze *text*; return counts, raw ARI score and grade/age reading."""
    words, sentences = _validate_text(text)
    characters = count_characters(text)
    score = ari_from_counts(characters, len(words), len(sentences))
    info = interpret_ari(score)
    return {
        "words": len(words),
        "sentences": len(sentences),
        "characters": characters,
        "avg_chars_per_word": characters / len(words),
        "avg_sentence_length": len(words) / len(sentences),
        "ari_score": score,
        "grade_level": info["grade_level"],
        "age_range": info["age_range"],
        "reading_level": info["reading_level"],
        "interpretation": info["interpretation"],
    }


def automated_readability_index(text):
    """Return only the raw ARI score for *text*."""
    return analyze_text(text)["ari_score"]
