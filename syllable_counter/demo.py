"""Demo: syllable counts for sample words, then a haiku check."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from syllable_counter import check_haiku, count_syllables

HAIKU = ["An old silent pond", "A frog jumps into the pond", "Splash silence again"]


def main():
    print("Syllable counter demo")
    print("=====================")
    for word in ["cat", "hello", "table", "beautiful", "computer", "syllable", "poem"]:
        print(f"  {word:<12} {count_syllables(word)} syllable(s)")
    result = check_haiku(HAIKU)
    print("\nHaiku check:")
    for line, n, exp in zip(HAIKU, result.counts, result.expected):
        print(f"  [{n}/{exp}] {line}")
    print(f"\nCounts {result.counts} vs expected {result.expected}: "
          f"{'valid haiku' if result.is_haiku else 'not a haiku'}")


if __name__ == "__main__":
    main()
