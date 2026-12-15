"""Dale-Chall Readability Formula analyzer.

Dale-Chall measures difficulty by vocabulary familiarity instead of
syllables: a word is "difficult" if it is not on a list of familiar
words (the original list has ~3,000 words known to most 4th graders;
this module embeds a 619-word subset of common English).

    PDW   = percent difficult words
    ASL   = average sentence length (words per sentence)
    Raw   = 0.1579 * PDW + 0.0496 * ASL
    Score = Raw + 3.6365   if PDW > 5, else Raw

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


FAMILIAR_WORDS = frozenset(
    """the of and a to in is you that it he was for on are as with his they i at be this have from or one had by word but not what all were we when your can said there use an each which she do how their if will up other about out many then them these so some her would make like him into time has look two more write go see number no way could people my than first water been call who oil its now find long down day did get come made may part over new sound take only little work know place year live me back give most very after thing our just name good sentence man think say great where help through much before line right too mean old any same tell boy follow came want show also around form three small set put end does another well large must big even such because turn here why ask went men read need land different home us move try kind hand picture again change off play spell air away animal house point page letter mother answer found study still learn should world high every near add food between own below country plant last school father keep tree never start city earth eye light thought head under story saw left few while along might close something seem next hard open example begin life always those both paper together got group often run cat dog sat mat sun book red blue green black white night morning happy sad fast slow hot cold warm cool rain snow wind fire sea river mountain road car train bus walk talk speak listen eat drink sleep wake sit stand jump laugh smile cry love friend family child woman girl baby king queen moon star sky cloud grass flower garden park shop store market money price buy sell pay door window room kitchen table chair bed floor wall roof key bag box cup plate spoon knife fork bread milk rice fruit apple banana orange egg fish meat chicken tea coffee sugar salt sweet sour evening today tomorrow yesterday week month spring summer autumn winter monday tuesday wednesday thursday friday saturday sunday north south east west front behind above inside outside far whose whom second third early late young short tall low bad wrong true false easy strong weak angry afraid tired hungry thirsty sick healthy rich poor free busy ready sure able across against among beside beyond during onto past until upon within without according become became began bring brought build built bought catch caught choose chose cut draw drew drive drove ate fall fell feel felt fly flew forget forgot gave grow grew hear heard hold held kept knew leave lose lost meet met paid ride rode ran sold send sent slept spoke spend spent stood took teach taught told throw threw understand understood wear wore win won wrote believe carry clean climb cook count dance decide describe die discover divide dry enjoy explain fail finish happen hope hurry improve include join kill offer order paint pass pick prepare pull push reach remember repeat rest return save serve share sing stay stop thank travel visit wait wash watch wish worry zero four five six seven eight nine ten hundred thousand million body face hair ear nose mouth tooth tongue neck arm finger leg foot toe heart blood bone skin doctor nurse teacher student class lesson question problem idea fact reason result sort system program government company area lot job business issue side service power hour game member law community team minute kid information parent others level office health person art war history party research moment himself force education""".split()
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


def find_difficult_words(text):
    """Return difficult words in *text*, in order, duplicates kept."""
    words, _ = _validate_text(text)
    return [w for w in words if not is_familiar_word(w)]


def interpret_dale_chall(score):
    """Map a Dale-Chall score to its grade band."""
    score = _validate_score(score, "Dale-Chall score")
    if score <= 4.9:
        return "4th grade or below"
    if score <= 5.9:
        return "5th-6th grade"
    if score <= 6.9:
        return "7th-8th grade"
    if score <= 7.9:
        return "9th-10th grade"
    if score <= 8.9:
        return "11th-12th grade"
    if score <= 9.9:
        return "college"
    return "college graduate"


def analyze_text(text):
    """Analyze *text*; return counts, difficult ratio and adjusted score."""
    words, sentences = _validate_text(text)
    difficult = find_difficult_words(text)
    asl = len(words) / len(sentences)
    pct_difficult = 100.0 * len(difficult) / len(words)
    raw = 0.1579 * pct_difficult + 0.0496 * asl
    adjusted = raw + 3.6365 if pct_difficult > 5 else raw
    return {
        "words": len(words),
        "sentences": len(sentences),
        "difficult_words": difficult,
        "unique_difficult_words": sorted({w.lower() for w in difficult}),
        "difficult_word_count": len(difficult),
        "difficult_ratio": len(difficult) / len(words),
        "percent_difficult_words": pct_difficult,
        "avg_sentence_length": asl,
        "raw_score": raw,
        "adjusted_score": adjusted,
        "interpretation": interpret_dale_chall(adjusted),
    }


def dale_chall_score(text):
    """Return only the adjusted Dale-Chall score for *text*."""
    return analyze_text(text)["adjusted_score"]
