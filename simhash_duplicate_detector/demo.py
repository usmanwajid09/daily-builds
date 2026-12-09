"""Demo: SimHash fingerprints and near-duplicate pairs."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simhash_duplicate_detector.simhash import (DuplicateDetector,
                                                hamming_distance, simhash)

DOCS = [
    ("news-a", "The city council approved the new budget for road "
               "repairs and public transport on Tuesday evening"),
    ("news-b", "The city council approved the new budget for road "
               "repairs and public transport on Tuesday night"),
    ("sports", "The football team scored three goals in the final "
               "match to win the championship trophy"),
    ("cooking", "Mix the flour sugar and butter then bake the cake "
                "in a hot oven for thirty minutes"),
]


def main():
    detector = DuplicateDetector(DOCS, max_distance=10)
    for doc_id, text in DOCS:
        print(f"{doc_id:8s} {simhash(text):016x}")
    print("distance news-a/news-b:",
          hamming_distance(simhash(DOCS[0][1]), simhash(DOCS[1][1])))
    pairs = detector.duplicate_pairs()
    for a, b, d in pairs:
        print(f"near-duplicate: {a} ~ {b} (distance {d})")
    return pairs


if __name__ == "__main__":
    main()
