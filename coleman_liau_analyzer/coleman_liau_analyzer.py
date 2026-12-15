"""Coleman-Liau Index analyzer.

Unlike the syllable-based formulas, Coleman-Liau uses character counts:

    L = average letters per 100 words
    S = average sentences per 100 words
    Index = 0.0588 * L - 0.296 * S - 15.8

The result estimates the US grade level needed to understand the text.
Only letters count toward L (digits and punctuation do not).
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


def count_letters(text):
    """Return the number of alphabetic characters in *text*."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return sum(1 for ch in text if ch.isalpha())


def interpret_coleman_liau(score):
    """Map a Coleman-Liau index to a plain-English band."""
    score = _validate_score(score, "Coleman-Liau index")
    if score < 1:
        return "below 1st grade"
    if score < 6:
        return "elementary school"
    if score < 9:
        return "middle school"
    if score < 13:
        return "high school"
    if score < 17:
        return "college"
    return "graduate level"


def analyze_text(text):
    """Analyze *text*; return counts, L, S, index and interpretation."""
    words, sentences = _validate_text(text)
    letters = count_letters(text)
    letters_per_100 = letters / len(words) * 100
    sentences_per_100 = len(sentences) / len(words) * 100
    index = 0.0588 * letters_per_100 - 0.296 * sentences_per_100 - 15.8
    return {
        "words": len(words),
        "sentences": len(sentences),
        "letters": letters,
        "avg_letters_per_word": letters / len(words),
        "letters_per_100_words": letters_per_100,
        "sentences_per_100_words": sentences_per_100,
        "coleman_liau_index": index,
        "interpretation": interpret_coleman_liau(index),
    }


def coleman_liau_index(text):
    """Return only the Coleman-Liau Index for *text*."""
    return analyze_text(text)["coleman_liau_index"]
