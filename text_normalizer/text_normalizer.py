"""Text normalization: unicode cleanup, contraction expansion, small
number-to-words conversion, whitespace/punctuation cleanup and case
handling. Standard library only.
"""

import re
import unicodedata

__all__ = ["TextNormalizer", "normalize", "number_to_words"]

_CONTRACTIONS = {
    "ain't": "is not",
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "isn't": "is not",
    "mustn't": "must not",
    "needn't": "need not",
    "shouldn't": "should not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "you've": "you have",
    "you'll": "you will",
    "you'd": "you would",
    "he's": "he is",
    "she's": "she is",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "here's": "here is",
    "what's": "what is",
    "where's": "where is",
    "who's": "who is",
    "let's": "let us",
    "we're": "we are",
    "we've": "we have",
    "we'll": "we will",
    "we'd": "we would",
    "they're": "they are",
    "they've": "they have",
    "they'll": "they will",
    "they'd": "they would",
    "'cause": "because",
    "'til": "until",
    "gonna": "going to",
    "wanna": "want to",
    "gotta": "got to",
}

_SMART_PUNCT = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u200b": "",
}

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
]
_TENS = [
    "", "", "twenty", "thirty", "forty", "fifty",
    "sixty", "seventy", "eighty", "ninety",
]


def number_to_words(n):
    """Spell out an integer from 0 to 999 as English words.

    Raises TypeError for non-integers (bools included) and ValueError
    for numbers outside 0..999.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("number_to_words expects an int, got %r" % type(n).__name__)
    if n < 0 or n > 999:
        raise ValueError("number_to_words only supports 0..999, got %d" % n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] if ones == 0 else "%s-%s" % (_TENS[tens], _ONES[ones])
    hundreds, rest = divmod(n, 100)
    if rest == 0:
        return "%s hundred" % _ONES[hundreds]
    return "%s hundred %s" % (_ONES[hundreds], number_to_words(rest))


def _clean_unicode(text):
    """NFKC-normalize, replace smart quotes/dashes, drop control chars."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(_SMART_PUNCT.get(ch, ch) for ch in text)
    return "".join(ch for ch in text if ch == "\n" or not unicodedata.category(ch).startswith("C"))


def _expand_contractions(text):
    pattern = re.compile(r"\b([A-Za-z]+(?:'[A-Za-z]+)?)\b")

    def repl(match):
        word = match.group(1)
        lower = word.lower()
        if lower in _CONTRACTIONS:
            expanded = _CONTRACTIONS[lower]
            if word[:1].isupper():
                expanded = expanded[:1].upper() + expanded[1:]
            return expanded
        return word

    return pattern.sub(repl, text)


def _numbers_to_words(text):
    def repl(match):
        num = int(match.group(0))
        if 0 <= num <= 999:
            return number_to_words(num)
        return match.group(0)

    return re.sub(r"\b\d+\b", repl, text)


def _apply_case(text, case):
    if case == "lower":
        return text.lower()
    if case == "upper":
        return text.upper()
    if case == "title":
        return text.title()
    if case == "sentence":
        text = text.lower()
        return re.sub(
            r"(^|[.!?]\s+)([a-z])",
            lambda m: m.group(1) + m.group(2).upper(),
            text,
        )
    if case == "preserve":
        return text
    raise ValueError(
        "case must be one of 'lower', 'upper', 'title', 'sentence', "
        "'preserve'; got %r" % case
    )


class TextNormalizer:
    """Configurable text normalizer.

    Parameters mirror :func:`normalize`; construct once and reuse for a
    batch of texts with identical settings.
    """

    def __init__(
        self,
        lowercase=True,
        expand_contractions=True,
        numbers_to_words=True,
        remove_punctuation=False,
        collapse_punctuation=True,
        strip_accents=False,
        case="preserve",
    ):
        self.lowercase = lowercase
        self.expand_contractions = expand_contractions
        self.numbers_to_words = numbers_to_words
        self.remove_punctuation = remove_punctuation
        self.collapse_punctuation = collapse_punctuation
        self.strip_accents = strip_accents
        self.case = case

    def normalize(self, text):
        """Normalize ``text`` and return the cleaned string."""
        if not isinstance(text, str):
            raise TypeError("text must be a str, got %r" % type(text).__name__)
        if not text.strip():
            raise ValueError("text must not be empty or whitespace-only")
        out = _clean_unicode(text)
        if self.strip_accents:
            out = "".join(
                ch for ch in unicodedata.normalize("NFKD", out)
                if not unicodedata.combining(ch)
            )
        if self.expand_contractions:
            out = _expand_contractions(out)
        if self.numbers_to_words:
            out = _numbers_to_words(out)
        if self.remove_punctuation:
            out = re.sub(r"[^\w\s]", " ", out)
        elif self.collapse_punctuation:
            out = re.sub(r"([!?.])\1+", r"\1", out)
        out = re.sub(r"\s+", " ", out).strip()
        if self.lowercase:
            out = out.lower()
        out = _apply_case(out, self.case)
        return out

    __call__ = normalize


def normalize(text, **kwargs):
    """Normalize ``text`` with the default settings (see TextNormalizer).

    Defaults: lowercase, expand contractions, spell out numbers 0-999,
    collapse repeated punctuation, single-space whitespace.
    """
    return TextNormalizer(**kwargs).normalize(text)
