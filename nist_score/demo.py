"""Demo: NIST (perfect = 5.0) for identical, near and disjoint text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nist_score.nist_score import corpus_nist, sentence_nist

REFERENCE = "the cat is sitting on the warm mat"
PAIRS = [
    ("identical", "the cat is sitting on the warm mat"),
    ("near (one word wrong)", "the cat is sitting on the warm rug"),
    ("too short", "the cat"),
    ("disjoint", "dogs bark loudly at night outside"),
]


def main():
    print(f"Reference: {REFERENCE!r}")
    for label, candidate in PAIRS:
        print(f"{label:26s} {candidate!r}")
        print(f"  NIST: {sentence_nist(candidate, REFERENCE):.4f} "
              f"(perfect match scores 5.0)")
    corpus = corpus_nist(
        [REFERENCE, "the dog runs in the park today"],
        [REFERENCE, "the dog runs in the park today"],
    )
    print(f"Corpus NIST (both perfect sentences): {corpus:.4f}")


if __name__ == "__main__":
    main()
