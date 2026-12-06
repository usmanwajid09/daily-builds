"""Lancaster stemmer (Paice, 1990) implemented from scratch.

The Lancaster (Paice) stemmer is the aggressive cousin of the Porter
stemmer: instead of five careful steps it runs one long ordered list of
suffix-stripping rules, each of which may delete a suffix, replace it,
or leave the word alone.  A rule only fires when the stem it would
leave behind is still plausible, and some rules only fire while the word
is still "intact" (no rule has changed it yet).  The result is shorter,
more aggressive stems than Porter produces -- "living" and "lively"
both become "liv", "maximum" becomes "maxim".
"""

import re

VOWELS = set("aeiou")

# Rules as (suffix, replacement, intact_only, min_stem, min_always).
# Ordered longest-suffix-first within each group, mirroring Paice's
# rule list: derivational endings first, then plural / tense endings,
# then the final tidy-up.  "intact_only" rules may only fire before any
# other rule has changed the word.  "min_stem" is the shortest stem a
# rule may leave behind once the word is no longer intact (an intact
# word only needs a 2-letter stem with a vowel); it stops late rules
# such as -er from over-stripping a word an earlier rule already
# shortened ("generalization" -> "gener", not "gen").  "min_always"
# applies the min_stem floor even to an intact word -- used for -ate,
# so "create" keeps its T ("creat") instead of collapsing to "cre".
RULES = [
    # Derivational endings (intact-only in Paice's original list).
    ("ization", "", True, 2, False),
    ("ational", "ate", True, 2, False),
    ("fulness", "", True, 2, False),
    ("ousness", "", True, 2, False),
    ("iveness", "", True, 2, False),
    ("ibility", "", True, 2, False),
    ("ability", "", True, 2, False),
    ("tional", "tion", True, 2, False),
    ("enci", "ence", True, 2, False),
    ("anci", "ance", True, 2, False),
    ("izer", "ize", True, 2, False),
    ("ation", "ate", True, 2, False),
    ("ator", "ate", True, 2, False),
    ("alism", "al", True, 2, False),
    ("aliti", "al", True, 2, False),
    ("iviti", "ive", True, 2, False),
    ("biliti", "ble", True, 2, False),
    ("logi", "log", True, 2, False),
    ("fulli", "", True, 2, False),
    ("lessli", "", True, 2, False),
    ("ousli", "ous", True, 2, False),
    ("entli", "ent", True, 2, False),
    # -ness / -ment / -ally family.
    ("ness", "", False, 2, False),
    ("ment", "", False, 2, False),
    ("ally", "", False, 2, False),
    ("ably", "", False, 2, False),
    ("ally", "al", True, 2, False),
    ("ance", "", False, 2, False),
    ("ence", "", False, 2, False),
    ("ancy", "", False, 2, False),
    ("ency", "", False, 2, False),
    ("sion", "d", False, 2, False),
    ("ion", "", False, 2, False),
    ("able", "", False, 2, False),
    ("ible", "", False, 2, False),
    ("ible", "e", True, 2, False),
    ("able", "e", True, 2, False),
    ("ant", "", False, 2, False),
    ("ent", "", False, 2, False),
    ("ism", "", False, 2, False),
    ("ate", "", False, 4, True),
    ("iti", "", False, 2, False),
    ("ous", "", False, 2, False),
    ("ive", "", False, 2, False),
    ("ize", "", False, 2, False),
    ("ise", "", False, 2, False),
    ("al", "", False, 2, False),
    ("ic", "", False, 2, False),
    ("er", "", False, 4, False),
    ("or", "", False, 4, False),
    ("ly", "", False, 2, False),
    ("ity", "", False, 2, False),
    ("ety", "", False, 2, False),
    # Plurals and verb endings.
    ("ies", "y", False, 2, False),
    ("sses", "ss", False, 2, False),
    ("ss", "ss", False, 2, False),
    ("s", "", False, 2, False),
    ("ing", "", False, 2, False),
    ("edly", "", False, 2, False),
    ("ed", "", False, 2, False),
    ("eed", "ee", False, 2, False),
    # Final tidy-up.
    ("e", "", False, 2, False),
    ("y", "i", False, 2, False),
    ("um", "", True, 2, False),
]


def _has_vowel(word):
    return any(ch in VOWELS for ch in word)


def _stem_once(word):
    """Apply the rule list to a single lowercase word.

    After a rule fires, scanning restarts from the first rule (as in
    Paice's original algorithm), so a suffix exposed by one rule can
    be stripped by an earlier rule -- e.g. "connections" loses the
    plural -s first and then -ion.  A safety cap bounds the passes.
    """
    intact = True
    current = word
    for _ in range(50):
        fired = False
        for suffix, replacement, intact_only, min_stem, min_always in RULES:
            if intact_only and not intact:
                continue
            if not current.endswith(suffix):
                continue
            stem = current[: -len(suffix)] + replacement if suffix else current
            # Stop condition (Paice): never strip down to a stem with
            # no vowel, and never leave fewer than two letters behind.
            if len(stem) < 2 or not _has_vowel(stem):
                continue
            # A rule that has already shortened the word may not leave
            # behind a stem shorter than its min_stem (and -ate applies
            # its floor even to an intact word).
            if (min_always or not intact) and len(stem) < min_stem:
                continue
            # A rule whose replacement equals its suffix ("ss" -> "ss")
            # protects the ending: the word is done, stop stripping.
            if suffix == replacement:
                return current
            current = stem
            intact = False
            fired = True
            break
        if not fired:
            break
    return current


class LancasterStemmer:
    """Aggressive rule-based stemmer (Paice / Lancaster, 1990)."""

    def __init__(self):
        self.rules = list(RULES)

    def stem(self, word):
        """Reduce ``word`` to its Lancaster stem.

        Raises:
            TypeError: if ``word`` is not a string.
            ValueError: if ``word`` is empty.
        """
        if not isinstance(word, str):
            raise TypeError("word must be a string")
        if not word:
            raise ValueError("word must not be empty")
        lowered = word.lower()
        if not lowered.isalpha():
            raise ValueError(f"word must contain letters only, got {word!r}")
        stemmed = _stem_once(lowered)
        # Undo a doubled consonant left by -ing / -ed stripping, e.g.
        # "hopping" -> "hopp" -> "hop" (but keep "ss", "ll", "zz").
        if (
            len(stemmed) >= 3
            and stemmed[-1] == stemmed[-2]
            and stemmed[-1] not in "lsz"
            and _has_vowel(stemmed[:-1])
        ):
            stemmed = stemmed[:-1]
        return stemmed

    def stem_text(self, text):
        """Stem every word in ``text``, leaving punctuation untouched."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        def _replace(match):
            return self.stem(match.group(0))

        return re.sub(r"[A-Za-z]+", _replace, text)


def stem(word):
    """Convenience wrapper: stem a single word."""
    return LancasterStemmer().stem(word)


def stem_text(text):
    """Convenience wrapper: stem every word in ``text``."""
    return LancasterStemmer().stem_text(text)
