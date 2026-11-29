"""Demo: edit distances, normalized similarity, and fuzzy search.

Shows Levenshtein vs Damerau-Levenshtein on a transposition, a
similarity score, and best-match ranking over a small dictionary —
the classic spell-checker use case.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edit_distance import (
    levenshtein,
    damerau_levenshtein,
    normalized_similarity,
    best_match,
    distance_matrix,
)

WORDS = ["apple", "apply", "apples", "banana", "grape", "pineapple"]


def main():
    print("Levenshtein:")
    print("  kitten -> sitting :", levenshtein("kitten", "sitting"))
    print("  flaw   -> lawn    :", levenshtein("flaw", "lawn"))
    print("  ''     -> abc     :", levenshtein("", "abc"))
    print()
    print("Transposition: 'ca' -> 'abc'")
    print("  Levenshtein :", levenshtein("ca", "abc"))
    print("  Damerau     :", damerau_levenshtein("ca", "abc"))
    print()
    print("Normalized similarity (Levenshtein):")
    print("  kitten / sitting : %.3f" % normalized_similarity("kitten", "sitting"))
    print("  apple  / apple   : %.3f" % normalized_similarity("apple", "apple"))
    print("  apple  / orange  : %.3f" % normalized_similarity("apple", "orange"))
    print()
    print("Fuzzy best match for 'aple' over %s:" % (WORDS,))
    for word, dist, sim in best_match("aple", WORDS, limit=3):
        print("  %-9s distance=%d similarity=%.3f" % (word, dist, sim))
    print()
    print("Pairwise distance matrix for ['cat', 'cut', 'dog']:")
    for row in distance_matrix(["cat", "cut", "dog"]):
        print(" ", row)


if __name__ == "__main__":
    main()
