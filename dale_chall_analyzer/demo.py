"""Demo: dale_chall_analyzer on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dale_chall_analyzer.dale_chall_analyzer import analyze_text, FAMILIAR_WORDS

SIMPLE = 'The cat sat on the mat. The dog ran in the sun. We like to read good books at home.'
COMPLEX = 'The interdisciplinary committee investigated the extraordinarily complicated relationship between institutional bureaucracy and administrative inefficiency. Consequently, numerous recommendations were formulated to facilitate organizational restructuring and improve operational accountability throughout the university.'


def main():
    print(f"Familiar-word list: {len(FAMILIAR_WORDS)} words")
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: Dale-Chall {r['adjusted_score']:.2f} "
              f"({r['interpretation']}) | difficult "
              f"{r['difficult_word_count']}/{r['words']} "
              f"({r['percent_difficult_words']:.1f}%)")
        print(f"  difficult: {r['unique_difficult_words'][:8]}")


if __name__ == "__main__":
    main()
