"""Demo: palindrome checks, longest substring, min insertions."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from palindrome_analyzer.palindrome_analyzer import analyze, is_palindrome

EXAMPLES = [
    "A man, a plan, a canal: Panama",
    "Was it a car or a cat I saw?",
    "hello",
    "babad",
    "character",
]


def main():
    for text in EXAMPLES:
        r = analyze(text)
        print(f"{text!r}: palindrome={r['is_palindrome']}, "
              f"longest={r['longest_palindromic_substring']!r} "
              f"({r['longest_length']} chars), "
              f"{r['palindromic_substring_count']} palindromic substrings, "
              f"min insertions={r['min_insertions']}")
    print(f"\n'No lemon, no melon' palindrome: "
          f"{is_palindrome('No lemon, no melon')}")


if __name__ == "__main__":
    main()
