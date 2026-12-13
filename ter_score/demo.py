"""Demo: TER (lower is better) for identical, shifted and disjoint text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ter_score.ter_score import corpus_ter, sentence_ter

REFERENCE = "the cat sat on the mat"
PAIRS = [
    ("identical", "the cat sat on the mat"),
    ("one substitution", "the cat sat on the rug"),
    ("phrases swapped (one shift)", "on the mat the cat sat"),
    ("disjoint", "dogs bark loudly at night now"),
]


def main():
    print(f"Reference: {REFERENCE!r}")
    for label, candidate in PAIRS:
        with_shifts = sentence_ter(candidate, REFERENCE)
        without = sentence_ter(candidate, REFERENCE, allow_shifts=False)
        print(f"{label:32s} {candidate!r}")
        print(f"  TER: {with_shifts:.4f}   (without shifts: {without:.4f})")
    corpus = corpus_ter(
        [REFERENCE, "the dog runs"],
        [REFERENCE, "the dog walks"],
    )
    print(f"Corpus TER (one perfect + one substitution): {corpus:.4f}")


if __name__ == "__main__":
    main()
