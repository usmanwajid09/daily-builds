"""Demo: longest common subsequence of two strings and two DNA strands."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lcs_dp.lcs_dp import lcs_length, lcs_sequence


def main():
    a, b = "ABCBDAB", "BDCABA"  # classic textbook example
    print(f"LCS({a!r}, {b!r}) = {lcs_sequence(a, b)!r} "
          f"(length {lcs_length(a, b)})")

    dna1, dna2 = "ACCGGTCGAGTGCGCGGAAGCCGGCCGAA", "GTCGTTCGGAATGCCGTTGCTCTGTAAA"
    print(f"DNA strands share an LCS of length {lcs_length(dna1, dna2)}: "
          f"{lcs_sequence(dna1, dna2)}")

    words1 = ["the", "quick", "brown", "fox", "jumps"]
    words2 = ["the", "lazy", "brown", "dog", "jumps", "high"]
    print(f"common word subsequence: {lcs_sequence(words1, words2)}")


if __name__ == "__main__":
    main()
