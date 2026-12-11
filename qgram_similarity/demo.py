"""Demo: q-gram similarity at q=2 and q=3 for a typo'd word."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qgram_similarity.qgram_similarity import (
    most_similar, qgram_distance, qgram_profile, qgram_similarity,
)

QUERY = "libary"
CANDIDATES = ["library", "liberty", "diary"]


def main():
    print(f"query: {QUERY!r}  profile(q=2): {dict(qgram_profile(QUERY))}")
    for q in (2, 3):
        ranked = most_similar(QUERY, CANDIDATES, q=q, top_k=None)
        print(f"q={q}: " + ", ".join(f"{c}={s:.3f}" for c, s in ranked))
    print("distance(libary, library) q=2:",
          qgram_distance(QUERY, "library"))
    print("similarity identical:", qgram_similarity("abc", "abc"))
    return most_similar(QUERY, CANDIDATES, top_k=1)


if __name__ == "__main__":
    main()
