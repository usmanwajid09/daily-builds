"""Demo: linsear_write_analyzer on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from linsear_write_analyzer.linsear_write_analyzer import analyze_text

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def main():
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: Linsear Write grade {r['grade_level']:.2f} "
              f"({r['interpretation']}) | easy {r['easy_words']}, "
              f"hard {r['hard_words']} of {r['words']} words, "
              f"{r['sample_count']} sample(s)")


if __name__ == "__main__":
    main()
