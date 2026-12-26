"""Demo: longest increasing subsequence (patience sorting, O(n log n))."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from longest_increasing_subsequence.longest_increasing_subsequence import (
    lis_length,
    lis_sequence,
)


def main():
    scores = [10, 9, 2, 5, 3, 7, 101, 18]
    print(f"sequence: {scores}")
    print(f"LIS: {lis_sequence(scores)} (length {lis_length(scores)})")

    prices = [7, 1, 5, 3, 6, 4, 8, 2, 9]
    print(f"\nprices: {prices}")
    print(f"longest rising run (subsequence): {lis_sequence(prices)}")

    repeated = [1, 2, 2, 3, 3, 4]
    print(f"\n{repeated}: strict LIS {lis_sequence(repeated)}, "
          f"non-decreasing {lis_sequence(repeated, strict=False)}")


if __name__ == "__main__":
    main()
