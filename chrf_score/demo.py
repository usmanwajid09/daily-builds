"""Demo: chrF / chrF++ for identical, near-miss and disjoint candidates."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chrf_score.chrf_score import corpus_chrf, sentence_chrf

REFERENCE = "the cat is sitting on the mat"
PAIRS = [
    ("identical", "the cat is sitting on the mat"),
    ("near (one word form off)", "the cat is sits on the mat"),
    ("near (one word wrong)", "the cat is sitting on the rug"),
    ("disjoint", "zzzzz qqqqq xxxxx"),
]


def main():
    print(f"Reference: {REFERENCE!r}")
    for label, candidate in PAIRS:
        chrf = sentence_chrf(candidate, REFERENCE)
        chrfpp = sentence_chrf(candidate, REFERENCE, word_order=2)
        print(f"{label:28s} {candidate!r}")
        print(f"  chrF: {chrf:.4f}   chrF++ (word_order=2): {chrfpp:.4f}")
    corpus = corpus_chrf(
        [REFERENCE, "the dog runs in the park"],
        [REFERENCE, "the dog runs in the park"],
    )
    print(f"Corpus chrF (both perfect sentences): {corpus:.4f}")


if __name__ == "__main__":
    main()
