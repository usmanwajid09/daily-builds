"""Demo: rhyme keys, perfect/slant pairs, and a poem's scheme."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rhyme_finder.rhyme_finder import (
    analyze_poem,
    find_rhymes,
    rhyme_key,
    rhyme_type,
)

POEM = [
    "The cat sat by the door",
    "And watched the falling rain",
    "It dreamed of mice and more",
    "Then slept through wind and rain",
]
WORDS = ["cat", "hat", "bat", "cap", "dog", "flat", "bit"]


def main():
    for word in ["cat", "night", "cake", "day", "sky"]:
        print(f"{word:<6} rhyme key: {rhyme_key(word)}")
    for a, b in [("cat", "hat"), ("cat", "cap"), ("cat", "bit"), ("cat", "dog")]:
        print(f"{a} / {b}: {rhyme_type(a, b)}")
    print(f"rhymes for 'cat' in {WORDS}: {find_rhymes('cat', WORDS)}")
    print(f"with slant: {find_rhymes('cat', WORDS, include_slant=True)}")
    result = analyze_poem(POEM)
    print(f"\nPoem scheme: {result['scheme']} "
          f"(end words {result['end_words']}, "
          f"{len(result['rhyming_pairs'])} rhyming pairs, "
          f"{result['rhyming_line_fraction']:.0%} of lines rhyme)")


if __name__ == "__main__":
    main()
