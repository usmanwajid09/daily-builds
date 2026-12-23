"""Demo: KMP search including overlapping matches."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from knuth_morris_pratt.knuth_morris_pratt import (
    build_lps,
    count_occurrences,
    find_all,
)


def main():
    text = "ABABDABACDABABCABAB"
    pattern = "ABABCABAB"
    print(f"text={text!r} pattern={pattern!r}")
    print(f"LPS table: {build_lps(pattern)}")
    print(f"matches at: {find_all(text, pattern)}")
    print(f"overlaps: find_all('aaaa', 'aa') = {find_all('aaaa', 'aa')} "
          f"(count={count_occurrences('aaaa', 'aa')})")
    print(f"no match: find_all('hello', 'xyz') = {find_all('hello', 'xyz')}")


if __name__ == "__main__":
    main()
