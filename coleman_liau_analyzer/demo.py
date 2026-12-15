"""Demo: coleman_liau_analyzer on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from coleman_liau_analyzer.coleman_liau_analyzer import analyze_text

SIMPLE = 'The cat sat on the mat. The dog ran in the sun. We like to read good books at home.'
COMPLEX = 'The interdisciplinary committee investigated the extraordinarily complicated relationship between institutional bureaucracy and administrative inefficiency. Consequently, numerous recommendations were formulated to facilitate organizational restructuring and improve operational accountability throughout the university.'


def main():
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: Coleman-Liau {r['coleman_liau_index']:.1f} "
              f"({r['interpretation']}) | {r['letters']} letters, "
              f"{r['avg_letters_per_word']:.2f} letters/word, "
              f"L={r['letters_per_100_words']:.1f} "
              f"S={r['sentences_per_100_words']:.1f}")


if __name__ == "__main__":
    main()
