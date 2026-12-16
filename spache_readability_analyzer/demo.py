"""Demo: spache_readability_analyzer on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spache_readability_analyzer.spache_readability_analyzer import (
    FAMILIAR_WORDS,
    analyze_text,
)

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def main():
    print(f"Familiar-word list: {len(FAMILIAR_WORDS)} words (subset)")
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: Spache grade {r['grade_level']:.2f} "
              f"({r['interpretation']}) | unfamiliar "
              f"{r['unfamiliar_word_count']}/{r['words']} "
              f"({r['percent_unfamiliar_words']:.1f}%)")
        print(f"  unfamiliar: {r['unique_unfamiliar_words'][:8]}")


if __name__ == "__main__":
    main()
