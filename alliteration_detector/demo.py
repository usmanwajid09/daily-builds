"""Demo: alliteration runs, score, and assonance."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from alliteration_detector.alliteration_detector import (
    analyze_text,
    initial_sound,
)

TEXTS = [
    "Peter Piper picked a peck of pickled peppers",
    "She sells sea shells by the sea shore",
    "The phone funnels funny photos",
    "A quick brown fox",
]


def main():
    for word in ["phone", "knight", "city", "cat", "ship"]:
        print(f"{word:<7} initial sound: {initial_sound(word)}")
    for text in TEXTS:
        r = analyze_text(text)
        runs = [(run["sound"], run["length"]) for run in r["runs"]]
        print(f"\n{text!r}\n  {r['word_count']} words, score {r['score']:.2f}, "
              f"{r['run_count']} runs {runs}, longest {r['longest_run']}, "
              f"assonance {[(g['vowel'], g['count']) for g in r['assonance']]}")


if __name__ == "__main__":
    main()
