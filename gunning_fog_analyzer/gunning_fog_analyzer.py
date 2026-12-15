"""Gunning Fog Index analyzer.

    Fog = 0.4 * ((words / sentences) + 100 * (complex words / words))

The result estimates the years of formal education needed to understand
the text on a first reading. A "complex" word has 3+ syllables, with the
classic exclusions: proper nouns (capitalised mid-sentence), and words
that only reach three syllables because of an -ed/-es ending
("completed", "increases"). Hyphenated compounds are tokenised into
their parts, so each part is judged on its own. Standard library only.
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


def is_complex_word(word, sentence_start=False):
    """True if *word* counts as complex for the Fog index.

    Proper nouns (capitalised, not at a sentence start) are excluded,
    as are words reaching 3 syllables only via an -ed/-es ending.
    """
    if not isinstance(word, str) or not re.search(r"[A-Za-z]", word):
        raise ValueError("word must contain at least one letter")
    clean = word.strip("'")
    if clean[:1].isupper() and not sentence_start:
        return False
    syllables = count_syllables(clean)
    if syllables < 3:
        return False
    lower = clean.lower()
    if lower.endswith(("ed", "es")) and syllables == 3:
        if count_syllables(lower[:-2]) < 3:
            return False
    return True


def find_complex_words(text):
    """Return complex words in *text*, in order, duplicates kept."""
    _validate_text(text)
    complex_words = []
    for sentence in split_sentences(text):
        for i, word in enumerate(tokenize_words(sentence)):
            if is_complex_word(word, sentence_start=(i == 0)):
                complex_words.append(word)
    return complex_words


def interpret_fog(score):
    """Map a Gunning Fog score to a plain-English band."""
    score = _validate_score(score, "fog index")
    if score < 6:
        return "very easy (below 6th grade)"
    if score < 9:
        return "easy (6th-8th grade)"
    if score < 12:
        return "fairly difficult (9th-11th grade)"
    if score < 15:
        return "difficult (high school senior / early college)"
    if score < 17:
        return "very difficult (college graduate)"
    return "extremely difficult (postgraduate)"


def analyze_text(text):
    """Analyze *text*; return counts, Fog index and interpretation."""
    words, sentences = _validate_text(text)
    complex_words = find_complex_words(text)
    asl = len(words) / len(sentences)
    pct_complex = 100.0 * len(complex_words) / len(words)
    fog = 0.4 * (asl + pct_complex)
    return {
        "words": len(words),
        "sentences": len(sentences),
        "complex_words": complex_words,
        "complex_word_count": len(complex_words),
        "avg_sentence_length": asl,
        "percent_complex_words": pct_complex,
        "fog_index": fog,
        "interpretation": interpret_fog(fog),
    }


def gunning_fog_index(text):
    """Return only the Gunning Fog Index for *text*."""
    return analyze_text(text)["fog_index"]
