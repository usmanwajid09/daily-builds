"""Spache Readability Formula analyzer, from scratch.

Spache (1953, revised 1974) was designed for primary-school texts
(grades 1-4), where syllable counts are less useful than whether a
child knows the word at all:

    Grade = 0.141 * ASL + 0.086 * PDW + 0.839

    ASL = average sentence length (words per sentence)
    PDW = percent of words NOT on the familiar-word list
          (the original list has ~1,000 words known to most
          1st-4th graders; this module embeds a subset of a few
          hundred very common words, so PDW — and therefore the
          grade — runs somewhat higher than with the full list)

Simple inflections of familiar words count as familiar ("books",
"walked", "walking", "quickly"). Standard library only.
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


# Subset of the Spache familiar-word list: very common early-reader words.
FAMILIAR_WORDS = frozenset(
    """the of and a to in is you that it he was for on are as with his they i
    at be this have from or one had by word but not what all were we when
    your can said there use an each which she do how their if will up other
    about out many then them these so some her would make like him into
    time has look two more write go see number no way could people my than
    first water been call who oil its now find long down day did get come
    made may part over new sound take only little work know place year live
    me back give most very after thing our just name good sentence man
    think say great where help through much before line right too mean old
    any same tell boy follow came want show also around form three small
    set put end does another well large must big even such because turn
    here why ask went men read need land different home us move try kind
    hand picture again change off play spell air away animal house point
    page letter mother answer found study still learn should world high
    every near add food between own below country plant last school father
    keep tree never start city earth eye light thought head under story saw
    left few while along might close something seem next hard open example
    begin life always those both paper together got group often run cat dog
    sat mat sun book red blue green black white night morning happy sad
    fast slow hot cold warm cool rain snow wind fire sea river road car
    train bus walk talk eat drink sleep sit stand jump laugh smile cry love
    friend family child woman girl baby king queen moon star sky cloud
    grass flower garden park shop store money buy sell door window room
    table chair bed floor wall key bag box cup bread milk rice fruit apple
    egg fish meat tea cake sweet today week month spring summer winter
    monday tuesday wednesday thursday friday saturday sunday north south
    east west front behind inside outside far early late young short tall
    low bad wrong true easy strong weak angry afraid tired hungry sick rich
    poor free busy ready sure able across against among beside during past
    until upon within without become began bring build catch choose cut
    draw drive fall feel fly forget grow hear hold keep leave lose meet pay
    ride sing speak spend teach throw wear win wish wash watch thank travel
    visit wait stop stay save rest reach pull push pick paint order offer
    join include hope hurry finish fail explain enjoy discover die decide
    dance count cook climb clean carry believe zero four five six seven
    eight nine ten hundred body face hair ear nose mouth neck arm finger
    leg foot heart bone skin doctor nurse teacher class question idea fact
    reason game member law team minute kid parent level office health art
    war history party moment force bird horse cow pig sheep duck hen frog
    bear lion tiger monkey snake ball doll toy kite boat ship plane bike
    hat shoe coat dress shirt sock glove scarf mitten boot button pocket
    spoon fork knife plate bowl glass bottle basket bucket broom towel soap
    brush comb mirror clock watch bell drum horn song story joke riddle ran
    """.split()
)


def _base_forms(word):
    """Yield *word* plus simple de-inflected forms to check familiarity."""
    w = word.lower().strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    forms = [w]
    if w.endswith("ies") and len(w) > 3:
        forms.append(w[:-3] + "y")
    if w.endswith("es") and len(w) > 2:
        forms.append(w[:-2])
    if w.endswith("s") and len(w) > 1:
        forms.append(w[:-1])
    if w.endswith("ing") and len(w) > 4:
        forms.extend([w[:-3], w[:-3] + "e"])
    if w.endswith("ed") and len(w) > 3:
        forms.extend([w[:-2], w[:-2] + "e", w[:-1]])
    if w.endswith("ly") and len(w) > 3:
        forms.append(w[:-2])
    return forms


def is_familiar_word(word):
    """True if *word* (or a simple inflection of it) is familiar."""
    if not isinstance(word, str) or not re.search(r"[A-Za-z]", word):
        raise ValueError("word must contain at least one letter")
    return any(form in FAMILIAR_WORDS for form in _base_forms(word))


def find_unfamiliar_words(text):
    """Return unfamiliar words in *text*, in order, duplicates kept."""
    words, _ = _validate_text(text)
    return [w for w in words if not is_familiar_word(w)]


def spache_from_counts(avg_sentence_length, percent_unfamiliar):
    """Spache grade from average sentence length and % unfamiliar words."""
    for name, value in (("avg_sentence_length", avg_sentence_length),
                        ("percent_unfamiliar", percent_unfamiliar)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a non-negative finite number")
    if percent_unfamiliar > 100:
        raise ValueError("percent_unfamiliar must not exceed 100")
    return 0.141 * avg_sentence_length + 0.086 * percent_unfamiliar + 0.839


def interpret_spache(grade):
    """Describe a Spache grade; the formula targets grades 1-4."""
    if isinstance(grade, bool) or not isinstance(grade, (int, float)):
        raise ValueError("grade must be a number")
    if not math.isfinite(grade):
        raise ValueError("grade must be finite")
    if grade < 1:
        return "below 1st grade (very easy)"
    if grade <= 4:
        return f"grade {grade:.1f} (primary school range)"
    return f"grade {grade:.1f} (above Spache's primary-school range)"


def analyze_text(text):
    """Analyze *text*; return counts, unfamiliar ratio and Spache grade."""
    words, sentences = _validate_text(text)
    unfamiliar = find_unfamiliar_words(text)
    asl = len(words) / len(sentences)
    pct_unfamiliar = 100.0 * len(unfamiliar) / len(words)
    grade = spache_from_counts(asl, pct_unfamiliar)
    return {
        "words": len(words),
        "sentences": len(sentences),
        "unfamiliar_words": unfamiliar,
        "unique_unfamiliar_words": sorted({w.lower() for w in unfamiliar}),
        "unfamiliar_word_count": len(unfamiliar),
        "unfamiliar_ratio": len(unfamiliar) / len(words),
        "percent_unfamiliar_words": pct_unfamiliar,
        "avg_sentence_length": asl,
        "grade_level": grade,
        "interpretation": interpret_spache(grade),
    }


def spache_score(text):
    """Return only the Spache grade level for *text*."""
    return analyze_text(text)["grade_level"]
