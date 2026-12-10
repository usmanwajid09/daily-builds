"""Demo: METEOR scores for good, scrambled and poor hypotheses."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from meteor_score.meteor import corpus_meteor, meteor, meteor_details

REFERENCE = "the cat sat on the mat"
HYPOTHESES = [
    "the cat sat on the mat",
    "the cat sat on mat",
    "mat the on sat cat the",
    "a dog slept under a tree",
]


def main():
    print(f"reference: {REFERENCE!r}")
    for hyp in HYPOTHESES:
        d = meteor_details(REFERENCE, hyp)
        print(f"  {hyp!r:<32} meteor {d['score']:.4f} "
              f"(P {d['precision']:.3f} R {d['recall']:.3f} "
              f"chunks {d['chunks']})")
    print("corpus meteor:",
          round(corpus_meteor([REFERENCE] * len(HYPOTHESES), HYPOTHESES), 4))
    return meteor(REFERENCE, HYPOTHESES[0])


if __name__ == "__main__":
    main()
