"""English Snowball (Porter2) stemmer.

Implements the Snowball English stemming algorithm: R1/R2 regions,
exception lists, steps 0-5, valid s-/li-endings, double consonants
and short syllables.  Reference: snowballstem.org/algorithms/english.
"""

__all__ = ["stem", "stem_text", "SnowballStemmer"]

_VOWELS = set("aeiouy")

_EXCEPTIONS = {
    "skis": "ski", "skies": "sky", "dying": "die", "lying": "lie",
    "tying": "tie", "idly": "idl", "gently": "gentl", "ugly": "ugli",
    "early": "earli", "only": "onli", "singly": "singl", "sky": "sky",
    "news": "news", "howe": "howe", "atlas": "atlas", "cosmos": "cosmos",
    "bias": "bias", "andes": "andes",
}
_INVARIANT = {"inning", "outing", "canning", "herring", "earring",
              "proceed", "exceed", "succeed"}
_DOUBLES = {"bb", "dd", "ff", "gg", "mm", "nn", "pp", "rr", "tt"}
_VALID_LI = set("cdeghkmnrt")


def _is_vowel(ch):
    return ch in _VOWELS  # 'Y' (marked consonantal y) is not a vowel


def _region_start(word, start):
    """Index where R-region beginning search at *start* begins."""
    for i in range(start + 1, len(word)):
        if _is_vowel(word[i - 1]) and not _is_vowel(word[i]):
            return i + 1
    return len(word)


def _r1_r2(word):
    if word.startswith(("gener", "arsen")):
        p1 = 5
    elif word.startswith("commun"):
        p1 = 6
    else:
        p1 = _region_start(word, 0)
    p2 = _region_start(word, p1) if p1 < len(word) else len(word)
    return p1, p2


def _short_syllable(word, end=None):
    """True if word[:end] ends in a short syllable."""
    w = word if end is None else word[:end]
    if len(w) >= 3:
        return (not _is_vowel(w[-3]) and _is_vowel(w[-2])
                and not _is_vowel(w[-1]) and w[-1] not in "wxY")
    if len(w) == 2:
        return _is_vowel(w[0]) and not _is_vowel(w[1])
    return False


def _contains_vowel(s):
    return any(_is_vowel(c) for c in s)


class SnowballStemmer:
    """Stateless English Snowball stemmer (instances are reusable)."""

    def stem(self, word):
        if not isinstance(word, str):
            raise TypeError("word must be a string")
        w = word.strip().lower()
        if not w:
            raise ValueError("word must not be empty")
        if not all(c.isalpha() or c == "'" for c in w):
            raise ValueError(f"word contains non-letter characters: {word!r}")
        if len(w) <= 2:
            return w
        if w in _EXCEPTIONS:
            return _EXCEPTIONS[w]

        # Mark consonantal y as Y.
        chars = list(w)
        if chars[0] == "y":
            chars[0] = "Y"
        for i in range(1, len(chars)):
            if chars[i] == "y" and _is_vowel(chars[i - 1]):
                chars[i] = "Y"
        w = "".join(chars)
        p1, p2 = _r1_r2(w)

        def in_r(suffix_start, p):
            return suffix_start >= p

        # Step 0
        for suf in ("'s'", "'s", "'"):
            if w.endswith(suf):
                w = w[:-len(suf)]
                break

        # Step 1a
        if w.endswith("sses"):
            w = w[:-2]
        elif w.endswith(("ied", "ies")):
            w = w[:-3] + ("i" if len(w) - 3 > 1 else "ie")
        elif w.endswith(("us", "ss")):
            pass
        elif w.endswith("s"):
            # Delete if some vowel occurs before, not immediately before s.
            if _contains_vowel(w[:-2]):
                w = w[:-1]

        if w in _INVARIANT:
            return w.replace("Y", "y")

        # Step 1b
        done = False
        for suf in ("eedly", "eed"):
            if w.endswith(suf):
                if in_r(len(w) - len(suf), p1):
                    w = w[:-len(suf)] + "ee"
                done = True
                break
        if not done:
            for suf in ("ingly", "edly", "ing", "ed"):
                if w.endswith(suf):
                    stem_part = w[:-len(suf)]
                    if _contains_vowel(stem_part):
                        w = stem_part
                        if w.endswith(("at", "bl", "iz")):
                            w += "e"
                        elif w[-2:] in _DOUBLES:
                            w = w[:-1]
                        elif p1 >= len(w) and _short_syllable(w):
                            w += "e"
                    break

        # Step 1c
        if len(w) > 2 and w[-1] in "yY" and not _is_vowel(w[-2]):
            w = w[:-1] + "i"

        # Step 2
        step2 = [
            ("ational", "ate"), ("iveness", "ive"), ("fulness", "ful"),
            ("ousness", "ous"), ("ization", "ize"), ("tional", "tion"),
            ("biliti", "ble"), ("lessli", "less"), ("fulli", "ful"),
            ("ousli", "ous"), ("alness", "al"), ("iviti", "ive"),
            ("enci", "ence"), ("anci", "ance"), ("abli", "able"),
            ("izer", "ize"), ("ator", "ate"), ("alli", "al"),
            ("bli", "ble"), ("ogi", "og"), ("li", ""),
        ]
        for suf, repl in step2:
            if w.endswith(suf) and in_r(len(w) - len(suf), p1):
                if suf == "ogi" and not (len(w) > 3 and w[-4] == "l"):
                    continue
                if suf == "li" and not (len(w) > 2 and w[-3] in _VALID_LI):
                    continue
                # 'bli'->'ble' in newer spec; 'abli' handled above first.
                w = w[:-len(suf)] + repl
                break

        # Step 3
        step3 = [
            ("ational", "ate"), ("tional", "tion"), ("alize", "al"),
            ("icate", "ic"), ("iciti", "ic"), ("ical", "ic"),
            ("ness", ""), ("ful", ""), ("ative", None),  # None: R2 only
        ]
        for suf, repl in step3:
            if w.endswith(suf):
                start = len(w) - len(suf)
                if repl is None:
                    if in_r(start, p2):
                        w = w[:start]
                elif in_r(start, p1):
                    w = w[:start] + repl
                break

        # Step 4
        step4 = ["ement", "ance", "ence", "able", "ible", "ment", "ant",
                 "ent", "ism", "ate", "iti", "ous", "ive", "ize", "ion",
                 "al", "er", "ic", "ou"]
        for suf in step4:
            if w.endswith(suf) and in_r(len(w) - len(suf), p2):
                if suf == "ion" and not (len(w) > 3 and w[-4] in "st"):
                    continue
                w = w[:-len(suf)]
                break

        # Step 5
        if w.endswith("e"):
            start = len(w) - 1
            if in_r(start, p2) or (in_r(start, p1)
                                   and not _short_syllable(w, len(w) - 1)):
                w = w[:-1]
        elif w.endswith("ll") and in_r(len(w) - 1, p2):
            w = w[:-1]

        return w.replace("Y", "y")


_DEFAULT = SnowballStemmer()


def stem(word):
    """Return the Snowball stem of a single English *word*."""
    return _DEFAULT.stem(word)


def stem_text(text):
    """Stem every whitespace-separated word in *text*, joined by spaces.

    Surrounding punctuation on each token is stripped before stemming.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    out = []
    for token in text.split():
        cleaned = token.strip(".,;:!?()[]{}\"'")
        if cleaned:
            out.append(stem(cleaned))
    return " ".join(out)
