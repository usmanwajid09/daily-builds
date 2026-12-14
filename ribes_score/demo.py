"""Demo: RIBES word-order scores for identical, swapped and reversed text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ribes_score.ribes_score import corpus_ribes, sentence_ribes

REFERENCE = "the cat sat on a mat"
PAIRS = [
    ("identical", "the cat sat on a mat"),
    ("near (one word wrong)", "the cat sat on a rug"),
    ("phrases swapped", "on a mat the cat sat"),
    ("fully reversed", "mat a on sat cat the"),
    ("disjoint", "dogs bark loudly at night"),
]


def main():
    print(f"Reference: {REFERENCE!r}")
    for label, candidate in PAIRS:
        print(f"{label:26s} {candidate!r}")
        print(f"  RIBES: {sentence_ribes(candidate, REFERENCE):.4f}")
    corpus = corpus_ribes(
        [REFERENCE, "the dog runs in the park"],
        [REFERENCE, "the dog runs in the park"],
    )
    print(f"Corpus RIBES (both perfect sentences): {corpus:.4f}")


if __name__ == "__main__":
    main()
