"""Demo: rhyme pairs, dictionary lookup, and an ABAB scheme."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rhyme_detector import do_rhyme, find_rhymes, rhyme_key, rhyme_scheme

POEM = [
    "I wandered lonely through the day",
    "and watched the fading evening light",
    "then turned and slowly made my way",
    "beneath the quiet stars of night",
]


def main():
    print("Rhyme detector demo")
    print("===================")
    for a, b in [("cat", "hat"), ("love", "dove"), ("love", "move"),
                 ("cake", "bake"), ("moon", "soon")]:
        print(f"  {a}/{b}: keys {rhyme_key(a)}/{rhyme_key(b)} -> rhyme={do_rhyme(a, b)}")
    print("\nRhymes for 'light':",
          find_rhymes("light", ["night", "day", "bright", "stone", "flight"]))
    print("\nPoem:")
    for line in POEM:
        print(" ", line)
    print(f"\nRhyme scheme: {rhyme_scheme(POEM)} (4 lines)")


if __name__ == "__main__":
    main()
