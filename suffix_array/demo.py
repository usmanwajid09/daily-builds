"""Demo: suffix array, LCP, search, and longest repeated substring."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from suffix_array.suffix_array import (
    build_suffix_array,
    count_occurrences,
    lcp_array,
    longest_repeated_substring,
    search,
    suffixes,
)


def main():
    text = "banana"
    sa = build_suffix_array(text)
    print(f"text = {text!r}")
    print(f"suffix array = {sa}")
    print(f"LCP array    = {lcp_array(text, sa)}")
    for pos, suffix in zip(sa, suffixes(text, sa)):
        print(f"  {pos}: {suffix}")
    print(f"search 'ana' -> {search(text, 'ana', sa)} "
          f"({count_occurrences(text, 'ana', sa)} occurrences, overlapping)")
    print(f"search 'xyz' -> {search(text, 'xyz', sa)}")
    substring, positions = longest_repeated_substring(text)
    print(f"longest repeated substring: {substring!r} at {positions}")

    passage = "the quick brown fox jumps over the lazy dog; the fox runs"
    substring, positions = longest_repeated_substring(passage)
    print(f"\npassage search 'the' -> {search(passage, 'the')}")
    print(f"passage longest repeat: {substring!r} at {positions}")


if __name__ == "__main__":
    main()
