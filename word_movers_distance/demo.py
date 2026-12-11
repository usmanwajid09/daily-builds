"""Demo: WMD with tiny hand-made 2-D embeddings (no shared words needed)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from word_movers_distance.word_movers_distance import (
    nearest_document, word_movers_distance,
)

# x ~ royalty, y ~ gender: king/queen/man/woman form a parallelogram.
EMBEDDINGS = {
    "king": [2.0, 1.0], "queen": [2.0, -1.0],
    "man": [0.0, 1.0], "woman": [0.0, -1.0],
    "cat": [-3.0, 3.0], "dog": [-3.0, 2.0],
}
QUERY = "king man"
DOCUMENTS = ["queen woman", "cat dog", "king queen"]


def main():
    print(f"query: {QUERY!r}")
    for doc in DOCUMENTS:
        exact = word_movers_distance(QUERY, doc, EMBEDDINGS)
        greedy = word_movers_distance(QUERY, doc, EMBEDDINGS, method="greedy")
        print(f"  {doc:<12} exact={exact:.3f}  greedy={greedy:.3f}")
    index, doc, distance = nearest_document(QUERY, DOCUMENTS, EMBEDDINGS)
    print(f"nearest: [{index}] {doc!r} at {distance:.3f}")
    return nearest_document(QUERY, DOCUMENTS, EMBEDDINGS)


if __name__ == "__main__":
    main()
