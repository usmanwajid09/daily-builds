"""Demo: anagram pairs, grouping, and near-anagrams."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anagram_checker.anagram_checker import (
    analyze,
    is_anagram,
    is_near_anagram,
    letter_difference,
    signature,
)

WORDS = ["listen", "silent", "enlist", "triangle", "integral",
         "cat", "act", "dog", "stressed", "desserts"]


def main():
    print(f"signature('listen') = {signature('listen')}")
    print(f"listen/silent anagram: {is_anagram('listen', 'silent')}")
    print(f"Dormitory/dirty room anagram: {is_anagram('Dormitory', 'dirty room')}")
    print(f"cat/bat near-anagram: {is_near_anagram('cat', 'bat')}, "
          f"cat/cats: {is_near_anagram('cat', 'cats')}, "
          f"cat/dog: {is_near_anagram('cat', 'dog')}")
    print(f"letter_difference('listen', 'listens'): "
          f"{letter_difference('listen', 'listens')}")
    result = analyze(WORDS)
    print(f"\n{result['word_count']} words -> {result['group_count']} anagram "
          f"groups, largest {result['largest_group']}, "
          f"{result['grouped_fraction']:.0%} of words grouped")
    for sig, group in result["groups"].items():
        print(f"  {sig}: {group}")


if __name__ == "__main__":
    main()
