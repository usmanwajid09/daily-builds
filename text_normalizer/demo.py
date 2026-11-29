"""Demo: text normalization on messy real-world-style input.

Shows unicode cleanup (smart quotes, em dash), contraction expansion,
small numbers spelled out, repeated punctuation collapsed, and
whitespace tidied.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_normalizer import TextNormalizer, normalize, number_to_words

RAW = "I\u2019ve got 3 cats\u2014and I can\u2019t believe it!!!   They\u2019re   so   cute\u2026"
MESSY = "  DON'T   shout!!!   I have 42   apples and 7 oranges.  "


def main():
    print("Raw:       ", repr(RAW))
    print("Normalized:", repr(normalize(RAW)))
    print()
    print("Raw:       ", repr(MESSY))
    print("Normalized:", repr(normalize(MESSY)))
    print()
    print("Numbers 0..999 -> words:")
    for n in (0, 7, 21, 42, 100, 115, 999):
        print("  %3d -> %s" % (n, number_to_words(n)))
    print()
    print("Case handling (sentence case):")
    print(" ", repr(normalize("hello world. this is a TEST.", case="sentence")))
    print()
    print("No contraction expansion / keep punctuation:")
    custom = TextNormalizer(expand_contractions=False, collapse_punctuation=False)
    print(" ", repr(custom.normalize("I can't wait!!! It's 5 o'clock.")))
    print()
    print("Strip accents:")
    accented = TextNormalizer(strip_accents=True)
    print(" ", repr(accented.normalize("Caf\u00e9 r\u00e9sum\u00e9 na\u00efve")))


if __name__ == "__main__":
    main()
