"""Demo: fuzzy-match a misspelled name against a candidate list."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dice_bigram_similarity.dice_bigram_similarity import (
    dice_similarity, most_similar,
)

QUERY = "michal"
CANDIDATES = ["michael", "michelle", "mitchell", "miguel", "rachel"]


def main():
    print(f"query: {QUERY!r}")
    for name, score in most_similar(QUERY, CANDIDATES, top_k=None):
        print(f"  {name:<10} {score:.3f}")
    print("night vs nacht:", round(dice_similarity("night", "nacht"), 3))
    return most_similar(QUERY, CANDIDATES, top_k=1)


if __name__ == "__main__":
    main()
