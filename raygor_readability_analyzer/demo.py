"""Demo: raygor_readability_analyzer on simple vs complex text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from raygor_readability_analyzer.raygor_readability_analyzer import analyze_text

SIMPLE = "The cat sat on the mat. The dog ran in the sun. We like to read good books at home."
COMPLEX = ("The interdisciplinary committee investigated the extraordinarily "
           "complicated relationship between institutional bureaucracy and "
           "administrative inefficiency. Consequently, numerous recommendations "
           "were formulated to facilitate organizational restructuring and "
           "improve operational accountability throughout the university.")


def main():
    for label, text in [("Simple ", SIMPLE), ("Complex", COMPLEX)]:
        r = analyze_text(text)
        print(f"{label}: Raygor grade ~{r['grade_estimate']:.2f} "
              f"(grade {r['grade_level']}, {r['interpretation']}) | "
              f"{r['long_words_per_100_words']:.1f} long words and "
              f"{r['sentences_per_100_words']:.1f} sentences per 100 words, "
              f"in graph range: {r['in_graph_range']}")
        print(f"  long words: {r['unique_long_words'][:8]}")


if __name__ == "__main__":
    main()
