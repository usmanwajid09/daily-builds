"""Demo: automated_readability_index on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automated_readability_index.automated_readability_index import analyze_text

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def main():
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: ARI {r['ari_score']:.2f} -> {r['interpretation']} | "
              f"{r['avg_chars_per_word']:.2f} chars/word, "
              f"{r['avg_sentence_length']:.1f} words/sentence")


if __name__ == "__main__":
    main()
