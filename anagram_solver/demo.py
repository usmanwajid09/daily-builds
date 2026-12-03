import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: anagram finding over the built-in word list."""

from anagram_solver.anagrams import (
    WORD_LIST,
    find_anagram_groups,
    find_anagrams,
    is_anagram,
)


def main():
    print("Built-in word list: %d words" % len(WORD_LIST))
    for query in ("listen", "race", "stop", "night"):
        print("Anagrams of %r: %s" % (query, find_anagrams(query)))
    print("is_anagram('listen', 'silent'): %s" % is_anagram("listen", "silent"))
    print("is_anagram('listen', 'enlist'): %s" % is_anagram("listen", "enlist"))
    print("is_anagram('race', 'care'): %s" % is_anagram("race", "care"))
    print("is_anagram('hello', 'world'): %s" % is_anagram("hello", "world"))
    groups = find_anagram_groups()
    print("Anagram groups (size >= 2): %d" % len(groups))
    print("Largest groups:")
    for group in groups[:5]:
        print("  %s" % ", ".join(group))


if __name__ == "__main__":
    main()
