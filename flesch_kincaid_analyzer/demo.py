"""Demo: flesch_kincaid_analyzer on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flesch_kincaid_analyzer.flesch_kincaid_analyzer import analyze_text

SIMPLE = 'The cat sat on the mat. The dog ran in the sun. We like to read good books at home.'
COMPLEX = 'The interdisciplinary committee investigated the extraordinarily complicated relationship between institutional bureaucracy and administrative inefficiency. Consequently, numerous recommendations were formulated to facilitate organizational restructuring and improve operational accountability throughout the university.'


def main():
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: {r['words']} words, {r['sentences']} sentences, "
              f"{r['syllables']} syllables")
        print(f"  Reading Ease {r['reading_ease']:.1f} "
              f"({r['reading_ease_interpretation']}) | "
              f"Grade {r['grade_level']:.1f} ({r['grade_interpretation']})")


if __name__ == "__main__":
    main()
