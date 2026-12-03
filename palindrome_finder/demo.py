import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: longest palindromic substring and palindrome sentences."""

from palindrome_finder.palindromes import (
    all_palindromic_substrings,
    count_palindromic_substrings,
    is_palindrome_sentence,
    longest_palindromic_substring,
)


def main():
    for text in ("babad", "racecar", "forgeeksskeegfor", "abacdfgdcaba"):
        longest = longest_palindromic_substring(text)
        print("Longest palindrome in %r: %r (length %d)"
              % (text, longest, len(longest)))
    print("All palindromic substrings (len >= 3) of 'babad': %s"
          % all_palindromic_substrings("babad"))
    print("Count in 'ababa': %d (min length 3)"
          % count_palindromic_substrings("ababa"))
    for sentence in (
        "A man, a plan, a canal: Panama",
        "Was it a car or a cat I saw?",
        "Hello world",
    ):
        print("Palindrome sentence %r: %s"
              % (sentence, is_palindrome_sentence(sentence)))


if __name__ == "__main__":
    main()
