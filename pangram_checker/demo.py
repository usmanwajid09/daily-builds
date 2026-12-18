"""Demo: pangrams, perfect pangrams, lipograms, shortest window."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pangram_checker.pangram_checker import (
    analyze,
    is_lipogram,
    missing_letters,
)

TEXTS = [
    "The quick brown fox jumps over the lazy dog",
    "Pack my box with five dozen liquor jugs",
    "Mr. Jock, TV quiz PhD, bags few lynx",  # perfect pangram
    "Hello world",
]


def main():
    for text in TEXTS:
        r = analyze(text)
        print(f"{text!r}\n  pangram={r['is_pangram']}, "
              f"perfect={r['is_perfect_pangram']}, "
              f"coverage={r['coverage']:.0%} "
              f"({r['distinct_letters']}/26), "
              f"missing={r['missing_letters'] or 'none'}, "
              f"shortest window={r['shortest_window_length']} chars")
    print(f"\nmissing from 'Hello world': {missing_letters('Hello world')}")
    lipogram = "A cat sat on a mat"  # no letter e
    print(f"{lipogram!r} avoids 'e': {is_lipogram(lipogram, 'e')}")


if __name__ == "__main__":
    main()
