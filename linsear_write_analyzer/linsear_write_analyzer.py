"""Linsear Write readability analyzer, from scratch.

Linsear Write (US Air Force, for technical manuals) works on 100-word
samples. In each sample, "easy" words (<= 2 syllables) score 1 point and
"hard" words (>= 3 syllables) score 3 points:

    raw   = (easy + 3 * hard) / sentences_in_sample
    grade = raw / 2            if raw > 20
    grade = (raw - 2) / 2      otherwise

This module builds samples by accumulating whole sentences until a
sample reaches at least 100 words (a final shorter sample, or a text
shorter than 100 words, is used as-is), scores each sample, and
averages the sample grades. Standard library only.
"""

import math
import re

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]*")

SAMPLE_WORDS = 100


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


def is_hard_word(word):
    """True if *word* has 3+ syllables (Linsear Write "hard" word)."""
    return count_syllables(word) >= 3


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


def count_easy_hard(words):
    """Return (easy, hard) counts for an iterable of words."""
    if isinstance(words, str) or not hasattr(words, "__iter__"):
        raise ValueError("words must be an iterable of words, not a string")
    easy = hard = 0
    for word in words:
        if is_hard_word(word):
            hard += 1
        else:
            easy += 1
    if easy + hard == 0:
        raise ValueError("words must not be empty")
    return easy, hard


def linsear_write_from_counts(easy, hard, sentences):
    """Grade level from one sample's easy/hard word and sentence counts."""
    for name, value in (("easy", easy), ("hard", hard),
                        ("sentences", sentences)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative finite number")
    if sentences == 0:
        raise ValueError("sentences must be positive")
    if easy + hard == 0:
        raise ValueError("sample must contain at least one word")
    raw = (easy + 3 * hard) / sentences
    return raw / 2 if raw > 20 else (raw - 2) / 2


def make_samples(text, sample_words=SAMPLE_WORDS):
    """Split *text* into ~100-word samples of whole sentences.

    Returns a list of dicts with the sample's words and sentence count.
    The last sample may be shorter than *sample_words*.
    """
    if isinstance(sample_words, bool) or not isinstance(sample_words, int):
        raise ValueError("sample_words must be an integer")
    if sample_words <= 0:
        raise ValueError("sample_words must be positive")
    _, sentences = _validate_text(text)
    samples, current = [], []
    current_words = 0
    for sentence in sentences:
        words = tokenize_words(sentence)
        current.append(sentence)
        current_words += len(words)
        if current_words >= sample_words:
            samples.append(current)
            current, current_words = [], 0
    if current:
        samples.append(current)
    return [{"sentences": len(s),
             "words": [w for sent in s for w in tokenize_words(sent)]}
            for s in samples]


def interpret_linsear_write(grade):
    """Describe a Linsear Write grade level in plain words."""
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
    return "very difficult (graduate level)"


def analyze_text(text):
    """Analyze *text*; average the Linsear Write grade over its samples."""
    words, sentences = _validate_text(text)
    easy, hard = count_easy_hard(words)
    sample_results = []
    for sample in make_samples(text):
        s_easy, s_hard = count_easy_hard(sample["words"])
        sample_results.append({
            "words": len(sample["words"]),
            "sentences": sample["sentences"],
            "easy_words": s_easy,
            "hard_words": s_hard,
            "grade_level": linsear_write_from_counts(
                s_easy, s_hard, sample["sentences"]),
        })
    grade = (sum(s["grade_level"] for s in sample_results)
             / len(sample_results))
    return {
        "words": len(words),
        "sentences": len(sentences),
        "easy_words": easy,
        "hard_words": hard,
        "hard_word_ratio": hard / len(words),
        "samples": sample_results,
        "sample_count": len(sample_results),
        "grade_level": grade,
        "interpretation": interpret_linsear_write(grade),
    }


def linsear_write_score(text):
    """Return only the Linsear Write grade level for *text*."""
    return analyze_text(text)["grade_level"]
