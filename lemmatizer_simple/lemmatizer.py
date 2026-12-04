"""Rule-based English lemmatizer, implemented from scratch.

Reduces inflected words to their dictionary (lemma) form using, in
order: a dictionary of irregular forms, plural/verb suffix rules
(``-ies`` -> ``-y``, ``-ing``/``-ed`` with doubled-consonant and
silent-``e`` handling, ``-s``/``-es``), and a small exception list for
words that must not be stripped (``bus``, ``this``, ``series`` ...).

The lemmatizer is deliberately conservative: it only strips a suffix
when the remaining stem is long enough to be a plausible word, and it
never touches words it does not recognise as inflected. Input is
lower-cased; :func:`lemmatize_sentence` keeps punctuation and spacing
intact.
"""

import re

__all__ = ["lemmatize", "lemmatize_sentence"]

# Irregular plurals, verb forms and comparatives.
IRREGULAR = {
    # irregular plurals
    "children": "child", "men": "man", "women": "woman",
    "feet": "foot", "teeth": "tooth", "geese": "goose",
    "mice": "mouse", "people": "person", "oxen": "ox",
    # irregular verbs
    "went": "go", "gone": "go", "took": "take", "taken": "take",
    "saw": "see", "seen": "see", "ate": "eat", "eaten": "eat",
    "drank": "drink", "drunk": "drink", "wrote": "write",
    "written": "write", "spoke": "speak", "spoken": "speak",
    "broke": "break", "broken": "break", "chose": "choose",
    "chosen": "choose", "drove": "drive", "driven": "drive",
    "gave": "give", "given": "give", "ran": "run",
    "swam": "swim", "swum": "swim", "sang": "sing", "sung": "sing",
    "was": "be", "were": "be", "been": "be", "is": "be",
    "are": "be", "am": "be", "has": "have", "had": "have",
    "does": "do", "did": "do", "done": "do",
    # irregular comparatives
    "better": "good", "best": "good", "worse": "bad", "worst": "bad",
    "less": "little", "least": "little", "more": "much", "most": "much",
}

# -ing / -ed forms whose lemma ends in a silent "e" (making -> make).
# These cannot be derived by a rule, so they are listed explicitly.
RESTORE_E = {
    "making": "make", "taking": "take", "writing": "write",
    "driving": "drive", "coming": "come", "having": "have",
    "giving": "give", "living": "live", "moving": "move",
    "using": "use", "loving": "love", "dancing": "dance",
    "hoping": "hope", "baking": "bake", "liking": "like",
    "saving": "save", "leaving": "leave", "closing": "close",
    "smiling": "smile", "typing": "type", "riding": "ride",
    "hiding": "hide", "liking": "like",
    "liked": "like", "hoped": "hope", "baked": "bake",
    "saved": "save", "closed": "close", "moved": "move",
    "lived": "live", "loved": "love", "used": "use",
    "typed": "type", "smiled": "smile", "danced": "dance",
    "hated": "hate", "named": "name", "chased": "chase",
    "shaped": "shape", "noted": "note", "voted": "vote",
}

# -ses plurals whose lemma ends in a silent "e" (houses -> house) or a
# bare "s" (buses -> bus); a plain suffix rule cannot tell them apart.
SES_EXCEPTIONS = {
    "buses": "bus", "houses": "house", "horses": "horse",
    "courses": "course", "nurses": "nurse", "loses": "lose",
    "uses": "use", "rises": "rise", "arises": "arise",
    "praises": "praise", "pauses": "pause", "closes": "close",
    "fuses": "fuse", "chooses": "choose", "refuses": "refuse",
}

# Words ending in "s" that are already lemmas and must not be stripped.
NO_STRIP_S = {
    "this", "his", "its", "us", "bus", "gas", "yes", "plus",
    "status", "series", "species", "analysis", "basis", "crisis",
    "news", "chaos", "bias", "alias", "atlas", "canvas",
}

_VOWELS = "aeiou"


def _is_consonant(word, i):
    return word[i] not in _VOWELS


def _strip_ing(word):
    """Lemmatize a word ending in -ing."""
    if word in RESTORE_E:
        return RESTORE_E[word]
    if word.endswith("ying") and len(word) > 4:
        # "studying" -> "study", "trying" -> "try"
        return word[:-4] + "y"
    stem = word[:-3]
    if len(stem) < 2:
        return word
    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
        # doubled consonant: "running" -> "run", "stopped" handled in -ed
        return stem[:-1]
    return stem


def _strip_ed(word):
    """Lemmatize a word ending in -ed."""
    if word in RESTORE_E:
        return RESTORE_E[word]
    if word.endswith("ied") and len(word) > 3:
        # "studied" -> "study", "tried" -> "try"
        return word[:-3] + "y"
    stem = word[:-2]
    if len(stem) < 2:
        return word
    if stem.endswith("e"):
        return stem
    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
        # doubled consonant: "stopped" -> "stop", "dropped" -> "drop"
        return stem[:-1]
    return stem


def _strip_plural(word):
    """Lemmatize a word ending in -s / -es."""
    if word in NO_STRIP_S or word.endswith("ss"):
        return word
    if word.endswith("ses") and word in SES_EXCEPTIONS:
        return SES_EXCEPTIONS[word]
    if word.endswith("ies") and len(word) > 4:
        # "stories" -> "story", "flies" -> "fly"
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes", "zes", "oes")):
        # "watches" -> "watch", "boxes" -> "box", "goes" -> "go"
        return word[:-2]
    if word.endswith("s") and len(word) > 3:
        return word[:-1]
    return word


def lemmatize(word):
    """Return the lemma of a single English word (lower-cased output).

    Raises:
        TypeError: if ``word`` is not a string.
        ValueError: if ``word`` is empty or contains no letters.
    """
    if not isinstance(word, str):
        raise TypeError(f"word must be a string, got {type(word).__name__}")
    cleaned = word.strip().lower()
    if not cleaned or not re.search(r"[a-z]", cleaned):
        raise ValueError(f"word must contain letters, got {word!r}")
    if not cleaned.isalpha():
        raise ValueError(
            f"word must contain only letters, got {word!r}")

    if cleaned in IRREGULAR:
        return IRREGULAR[cleaned]
    if cleaned in RESTORE_E:
        return RESTORE_E[cleaned]
    if cleaned in NO_STRIP_S:
        return cleaned

    if len(cleaned) > 4 and cleaned.endswith("ing"):
        return _strip_ing(cleaned)
    if len(cleaned) > 3 and cleaned.endswith("ed"):
        return _strip_ed(cleaned)
    if len(cleaned) > 3 and cleaned.endswith("s"):
        return _strip_plural(cleaned)
    return cleaned


def lemmatize_sentence(sentence):
    """Lemmatize every word in ``sentence``, keeping punctuation.

    Raises:
        TypeError: if ``sentence`` is not a string.
        ValueError: if ``sentence`` is empty.
    """
    if not isinstance(sentence, str):
        raise TypeError(
            f"sentence must be a string, got {type(sentence).__name__}")
    if not sentence.strip():
        raise ValueError("sentence must not be empty")

    def _replace(match):
        return lemmatize(match.group(0))

    return re.sub(r"[A-Za-z]+", _replace, sentence.lower())
