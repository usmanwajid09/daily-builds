"""Flesch Reading Ease and Flesch-Kincaid Grade Level analyzer.

Both scores come from two averages: average sentence length (words per
sentence) and average syllables per word.

    Reading Ease = 206.835 - 1.015 * ASL - 84.6 * ASW   (higher = easier)
    Grade Level  = 0.39 * ASL + 11.8 * ASW - 15.59      (US school grade)

Standard library only.
"""

import math
import re

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")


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
    Short words (<= 3 letters) count as one syllable. This is the usual
    readability-formula approximation, not a dictionary lookup.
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
    """Return (words, sentences) or raise ValueError for unusable text."""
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


def _validate_score(score, name="score"):
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(score):
        raise ValueError(f"{name} must be finite")
    return float(score)


def interpret_reading_ease(score):
    """Map a Flesch Reading Ease score to its plain-English band."""
    score = _validate_score(score, "reading ease score")
    if score >= 90:
        return "very easy (5th grade)"
    if score >= 80:
        return "easy (6th grade)"
    if score >= 70:
        return "fairly easy (7th grade)"
    if score >= 60:
        return "standard (8th-9th grade)"
    if score >= 50:
        return "fairly difficult (10th-12th grade)"
    if score >= 30:
        return "difficult (college)"
    return "very difficult (college graduate)"


def interpret_grade(grade):
    """Map a Flesch-Kincaid grade level to a plain-English band."""
    grade = _validate_score(grade, "grade level")
    if grade < 1:
        return "below 1st grade"
    if grade < 6:
        return "elementary school"
    if grade < 9:
        return "middle school"
    if grade < 13:
        return "high school"
    if grade < 17:
        return "college"
    return "graduate level"


def analyze_text(text):
    """Analyze *text*; return counts, both scores and interpretations."""
    words, sentences = _validate_text(text)
    syllables = sum(count_syllables(w) for w in words)
    asl = len(words) / len(sentences)
    asw = syllables / len(words)
    ease = 206.835 - 1.015 * asl - 84.6 * asw
    grade = 0.39 * asl + 11.8 * asw - 15.59
    return {
        "words": len(words),
        "sentences": len(sentences),
        "syllables": syllables,
        "avg_sentence_length": asl,
        "avg_syllables_per_word": asw,
        "reading_ease": ease,
        "grade_level": grade,
        "reading_ease_interpretation": interpret_reading_ease(ease),
        "grade_interpretation": interpret_grade(grade),
    }


def flesch_reading_ease(text):
    """Return only the Flesch Reading Ease score for *text*."""
    return analyze_text(text)["reading_ease"]


def flesch_kincaid_grade(text):
    """Return only the Flesch-Kincaid Grade Level for *text*."""
    return analyze_text(text)["grade_level"]
