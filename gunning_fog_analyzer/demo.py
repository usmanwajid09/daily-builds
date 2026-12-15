"""Demo: gunning_fog_analyzer on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gunning_fog_analyzer.gunning_fog_analyzer import analyze_text

SIMPLE = 'The cat sat on the mat. The dog ran in the sun. We like to read good books at home.'
COMPLEX = 'The interdisciplinary committee investigated the extraordinarily complicated relationship between institutional bureaucracy and administrative inefficiency. Consequently, numerous recommendations were formulated to facilitate organizational restructuring and improve operational accountability throughout the university.'


def main():
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: Fog {r['fog_index']:.1f} ({r['interpretation']}) | "
              f"{r['complex_word_count']}/{r['words']} complex words "
              f"({r['percent_complex_words']:.1f}%)")
        print(f"  complex: {r['complex_words'][:8]}")


if __name__ == "__main__":
    main()
