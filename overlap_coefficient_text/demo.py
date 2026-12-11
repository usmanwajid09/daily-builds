"""Demo: find which document contains a short query's tokens."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from overlap_coefficient_text.overlap_coefficient_text import (
    containment, jaccard, overlap_coefficient, search,
)

QUERY = "machine learning models"
DOCUMENTS = [
    "deep learning models for computer vision tasks",
    "an introduction to machine learning models and data pipelines",
    "cooking recipes for quick weeknight dinners",
]


def main():
    print(f"query: {QUERY!r}")
    for index, doc, score in search(QUERY, DOCUMENTS, top_k=None):
        print(f"  [{index}] overlap={score:.3f}  {doc}")
    best = DOCUMENTS[1]
    print("containment(query in best):", containment(QUERY, best))
    print("jaccard(query, best):", round(jaccard(QUERY, best), 3),
          "vs overlap:", overlap_coefficient(QUERY, best))
    return search(QUERY, DOCUMENTS, top_k=1)


if __name__ == "__main__":
    main()
