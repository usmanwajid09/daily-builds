"""Sentence segmentation with abbreviation, decimal, ellipsis and
quote handling. Returns sentences and their character spans.
Standard library only.
"""

import re

__all__ = ["SentenceTokenizer", "tokenize", "tokenize_with_spans"]

# Abbreviations that end in a period but do not end a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc",
    "e.g", "i.e", "a.m", "p.m", "u.s", "u.k", "u.s.a", "approx",
    "appt", "dept", "est", "fig", "gen", "gov", "inc", "ltd",
    "no", "vol", "rev", "capt", "lt", "sgt", "col", "gen", "hon",
    "pres", "sen", "rep", "jan", "feb", "mar", "apr", "jun", "jul",
    "aug", "sep", "sept", "oct", "nov", "dec", "ave", "blvd", "rd",
}

# A word that looks like an initialism: U.S.A., Ph.D., e.g.
_INITIALISM_RE = re.compile(r"^(?:[A-Za-z]\.){2,}[A-Za-z]?\.?$")


def _is_abbreviation(word):
    """True if ``word`` (with trailing period stripped) is a known
    abbreviation or looks like an initialism (U.S.A., Ph.D.)."""
    core = word.rstrip(".").lower()
    if core in _ABBREVIATIONS:
        return True
    if _INITIALISM_RE.match(word):
        return True
    return False


class SentenceTokenizer:
    """Split text into sentences, keeping abbreviations, decimals and
    quoted speech intact.
    """

    def tokenize(self, text):
        """Return the list of sentences in ``text`` (whitespace-trimmed)."""
        return [sentence for sentence, _, _ in self.tokenize_with_spans(text)]

    def tokenize_with_spans(self, text):
        """Return ``[(sentence, start, end), ...]`` with character spans
        into the original text (start/end cover the trimmed sentence)."""
        if not isinstance(text, str):
            raise TypeError("text must be a str, got %r" % type(text).__name__)
        if not text.strip():
            raise ValueError("text must not be empty or whitespace-only")

        boundaries = []  # indices just past each sentence-ending mark
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if ch in ".!?":
                # Consume a run of the same mark ("...", "!!!").
                j = i
                while j < n and text[j] == ch:
                    j += 1
                is_ellipsis = ch == "." and j - i >= 2
                # Decimal point: digit on both sides -> never a boundary.
                if (
                    ch == "."
                    and i > 0
                    and i + 1 < n
                    and text[i - 1].isdigit()
                    and text[i + 1].isdigit()
                ):
                    i = j
                    continue
                # Period inside an initialism (U.S.A., Ph.D., e.g.): the
                # next character is a letter followed by another period.
                if ch == "." and re.match(r"[A-Za-z]\.", text[j:]):
                    i = j
                    continue
                # Consume closing quotes / brackets after the mark.
                k = j
                while k < n and text[k] in "\"'\u201d\u2019)]}":
                    k += 1
                # What follows decides whether this really ends a sentence.
                rest = text[k:]
                if not rest.strip():
                    boundaries.append(k)
                    i = k
                    continue
                nxt = rest.lstrip()
                # Next sentence starts with an uppercase letter, a digit,
                # or an opening quote followed by uppercase.
                starts_new = bool(
                    nxt
                    and (
                        nxt[0].isupper()
                        or nxt[0].isdigit()
                        or (nxt[0] in "\"'\u201c\u2018(" and len(nxt) > 1 and nxt[1].isupper())
                    )
                )
                if not starts_new:
                    i = j
                    continue
                # Abbreviation check: the word right before the period.
                if ch == "." and not is_ellipsis:
                    m = re.search(r"([A-Za-z][A-Za-z.]*)\.$", text[:j].rstrip())
                    if m and _is_abbreviation(m.group(1) + "."):
                        # "e.g. this" is mid-sentence; but a capital after
                        # an abbreviation that is itself a sentence end
                        # (e.g. "He met Dr. Smith") is handled because the
                        # abbreviation is not the last word before the
                        # boundary -- here it IS the last word, so skip.
                        i = j
                        continue
                boundaries.append(k)
                i = k
                continue
            i += 1

        sentences = []
        start = 0
        for end in boundaries:
            chunk = text[start:end]
            stripped = chunk.strip()
            if stripped:
                lead = len(chunk) - len(chunk.lstrip())
                sentences.append((stripped, start + lead, start + lead + len(stripped)))
            start = end
        tail = text[start:].strip()
        if tail:
            lead = len(text[start:]) - len(text[start:].lstrip())
            sentences.append((tail, start + lead, start + lead + len(tail)))
        return sentences


def tokenize(text):
    """Split ``text`` into a list of sentences."""
    return SentenceTokenizer().tokenize(text)


def tokenize_with_spans(text):
    """Split ``text`` into ``[(sentence, start, end), ...]``."""
    return SentenceTokenizer().tokenize_with_spans(text)
