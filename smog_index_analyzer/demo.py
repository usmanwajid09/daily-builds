"""Demo: smog_index_analyzer on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smog_index_analyzer.smog_index_analyzer import analyze_text

SIMPLE = 'The cat sat on the mat. The dog ran in the sun. We like to read good books at home.'
COMPLEX = 'The interdisciplinary committee investigated the extraordinarily complicated relationship between institutional bureaucracy and administrative inefficiency. Consequently, numerous recommendations were formulated to facilitate organizational restructuring and improve operational accountability throughout the university.'


def main():
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: SMOG {r['smog_index']:.1f} ({r['interpretation']}) | "
              f"{r['polysyllable_count']} polysyllables in "
              f"{r['sentences']} sentences")
        print(f"  polysyllables: {r['polysyllables'][:8]}")
        print(f"  reliable={r['reliable']} warning={r['warning']}")


if __name__ == "__main__":
    main()
