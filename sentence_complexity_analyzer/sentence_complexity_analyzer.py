"""Sentence complexity analysis: length, clauses, and passive voice.

Each sentence is scored from three transparent ingredients:

- **Length**: word count (longer sentences are harder to parse).
- **Clause markers**: subordinators (``because``, ``although``,
  ``while`` ...) and relative pronouns (``which``, ``who``, ``that``)
  that introduce extra clauses.
- **Passive voice**: a be-verb (``is``, ``was``, ``were`` ...) followed
  by an optional adverb and a past participle (``-ed``/``-en`` ending or
  a common irregular such as ``written``).

Complexity score (0-100)::

    2 * words + 12 * clause_markers + 8 * passive_constructions
    + 5 * max(0, mean_word_length - 4)

capped at 100.  Levels: <25 simple, <50 moderate, <75 complex, else
very complex.  The document summary adds length statistics and a Flesch
reading-ease estimate from a vowel-group syllable counter.
"""

import math
import re
from collections import Counter

import numpy as np

_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
_SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)")

SUBORDINATORS = {
    "after", "although", "as", "because", "before", "even", "if",
    "once", "since", "so", "though", "unless", "until", "when",
    "whenever", "whereas", "wherever", "whether", "while",
}

RELATIVE_PRONOUNS = {"that", "which", "who", "whom", "whose"}

BE_VERBS = {
    "am", "are", "be", "been", "being", "is", "was", "were",
}

IRREGULAR_PARTICIPLES = {
    "born", "brought", "built", "chosen", "done", "driven", "eaten",
    "given", "gone", "known", "made", "seen", "sent", "shown", "taken",
    "thought", "told", "written",
}


def split_sentences(text):
    """Split *text* into sentences on ``.``/``!``/``?`` boundaries."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    sentences = [s.strip() for s in _SENTENCE_RE.findall(text)
                 if _WORD_RE.search(s.lower())]
    if not sentences:
        raise ValueError("text contains no sentences with words")
    return sentences


def _words(sentence):
    if not isinstance(sentence, str) or not sentence.strip():
        raise ValueError("sentence must be a non-empty string")
    words = _WORD_RE.findall(sentence.lower())
    if not words:
        raise ValueError("sentence contains no alphabetic words")
    return words


def count_syllables(word):
    """Estimate syllables in *word* by counting vowel groups."""
    if not isinstance(word, str) or not word.strip():
        raise ValueError("word must be a non-empty string")
    cleaned = re.sub(r"[^a-z]", "", word.lower())
    if not cleaned:
        raise ValueError("word contains no letters")
    groups = len(re.findall(r"[aeiouy]+", cleaned))
    # Silent trailing e ("make"), but consonant+"le" is its own
    # syllable ("table"), so keep that one.
    syllabic_le = (cleaned.endswith("le") and len(cleaned) > 2
                   and cleaned[-3] not in "aeiouy")
    if cleaned.endswith("e") and groups > 1 and not syllabic_le:
        groups -= 1
    return max(1, groups)


def _is_participle(word):
    return word in IRREGULAR_PARTICIPLES or (
        len(word) > 3 and (word.endswith("ed") or word.endswith("en")))


def count_passive_constructions(words):
    """Count be-verb (+ optional adverb) + past-participle patterns."""
    count = 0
    for i, word in enumerate(words):
        if word not in BE_VERBS:
            continue
        j = i + 1
        if j < len(words) and words[j].endswith("ly"):
            j += 1  # skip one adverb: "was quickly written"
        if j < len(words) and _is_participle(words[j]):
            count += 1
    return count


def complexity_level(score):
    """Map a 0-100 complexity score to a level label."""
    if not isinstance(score, (int, float)) or isinstance(score, bool) \
            or not 0 <= score <= 100:
        raise ValueError("score must be a number between 0 and 100")
    if score < 25:
        return "simple"
    if score < 50:
        return "moderate"
    if score < 75:
        return "complex"
    return "very complex"


def analyze_sentence(sentence):
    """Complexity breakdown for a single sentence (see module docstring)."""
    words = _words(sentence)
    markers = Counter(w for w in words
                      if w in SUBORDINATORS or w in RELATIVE_PRONOUNS)
    clause_markers = sum(markers.values())
    passive = count_passive_constructions(words)
    mean_word_length = sum(len(w) for w in words) / len(words)

    score = (2 * len(words) + 12 * clause_markers + 8 * passive
             + 5 * max(0.0, mean_word_length - 4))
    score = round(min(100.0, score), 2)
    return {
        "sentence": sentence.strip(),
        "word_count": len(words),
        "clause_marker_count": clause_markers,
        "clause_markers": dict(sorted(markers.items())),
        "passive_count": passive,
        "is_passive": passive > 0,
        "mean_word_length": mean_word_length,
        "complexity_score": score,
        "level": complexity_level(score),
    }


def analyze_text(text):
    """Per-sentence analysis plus a document-level summary dict."""
    sentences = split_sentences(text)
    analyses = [analyze_sentence(s) for s in sentences]
    lengths = np.array([a["word_count"] for a in analyses], dtype=float)
    scores = [a["complexity_score"] for a in analyses]
    total_words = int(lengths.sum())
    total_syllables = sum(
        count_syllables(w)
        for s in sentences for w in _WORD_RE.findall(s.lower()))

    # Flesch reading ease: higher = easier to read.
    flesch = (206.835
              - 1.015 * (total_words / len(sentences))
              - 84.6 * (total_syllables / total_words))

    return {
        "sentences": analyses,
        "sentence_count": len(sentences),
        "total_words": total_words,
        "mean_sentence_length": float(lengths.mean()),
        "median_sentence_length": float(np.median(lengths)),
        "std_sentence_length": float(lengths.std()),
        "min_sentence_length": int(lengths.min()),
        "max_sentence_length": int(lengths.max()),
        "total_clause_markers": sum(
            a["clause_marker_count"] for a in analyses),
        "clause_markers_per_sentence": (
            sum(a["clause_marker_count"] for a in analyses)
            / len(sentences)),
        "passive_sentence_ratio": (
            sum(1 for a in analyses if a["is_passive"]) / len(sentences)),
        "mean_complexity_score": sum(scores) / len(scores),
        "flesch_reading_ease": flesch,
        "level_counts": dict(Counter(a["level"] for a in analyses)),
    }
