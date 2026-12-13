"""Demo: GLEU for identical, near-miss, short and disjoint candidates."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gleu_score.gleu_score import corpus_gleu, precision_recall, sentence_gleu

REFERENCE = "the cat is sitting on the mat"
PAIRS = [
    ("identical", "the cat is sitting on the mat"),
    ("near (one word wrong)", "the cat is sitting on the rug"),
    ("too short", "the cat"),
    ("disjoint", "dogs bark loudly at night"),
]


def main():
    print(f"Reference: {REFERENCE!r}")
    for label, candidate in PAIRS:
        precision, recall = precision_recall(candidate, REFERENCE)
        print(f"{label:26s} {candidate!r}")
        print(f"  GLEU: {sentence_gleu(candidate, REFERENCE):.4f}   "
              f"(precision {precision:.4f}, recall {recall:.4f})")
    corpus = corpus_gleu(
        [REFERENCE, "the dog runs in the park"],
        [REFERENCE, "the dog runs in the park"],
    )
    print(f"Corpus GLEU (both perfect sentences): {corpus:.4f}")


if __name__ == "__main__":
    main()
