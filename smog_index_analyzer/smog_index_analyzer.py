"""SMOG Index analyzer.

    SMOG = 1.043 * sqrt(polysyllables * 30 / sentences) + 3.1291

A polysyllable is a word of 3+ syllables. The result estimates the
years of education needed to understand the text. SMOG was calibrated
on samples of 30 sentences, so shorter texts still get a score but are
flagged with ``warning``/``reliable=False``. Standard library only.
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


RECOMMENDED_SENTENCES = 30


def find_polysyllables(text):
    """Return words of 3+ syllables in *text*, in order, duplicates kept."""
    words, _ = _validate_text(text)
    return [w for w in words if count_syllables(w) >= 3]


def count_polysyllables(text):
    """Return how many polysyllabic (3+ syllable) words *text* has."""
    return len(find_polysyllables(text))


def interpret_smog(score):
    """Map a SMOG score to a plain-English band."""
    score = _validate_score(score, "SMOG index")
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
    """Analyze *text*; return counts, SMOG index, interpretation, warning.

    ``warning`` is None for 30+ sentences; below that it explains that
    SMOG was calibrated on 30-sentence samples and ``reliable`` is False.
    """
    words, sentences = _validate_text(text)
    polysyllables = find_polysyllables(text)
    smog = 1.043 * math.sqrt(len(polysyllables) * 30 / len(sentences)) + 3.1291
    reliable = len(sentences) >= RECOMMENDED_SENTENCES
    warning = None
    if not reliable:
        warning = (f"SMOG is calibrated on {RECOMMENDED_SENTENCES} sentences; "
                   f"this text has {len(sentences)}, so treat the score as "
                   "approximate.")
    return {
        "words": len(words),
        "sentences": len(sentences),
        "polysyllables": polysyllables,
        "polysyllable_count": len(polysyllables),
        "smog_index": smog,
        "interpretation": interpret_smog(smog),
        "reliable": reliable,
        "warning": warning,
    }


def smog_index(text):
    """Return only the SMOG Index for *text* (see analyze_text warnings)."""
    return analyze_text(text)["smog_index"]
