"""Demo: CIDEr scores for image-caption style candidates."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cider_score.cider import cider, corpus_cider

REFERENCES = [
    "a cat sits on a mat",
    "a cat is sitting on the mat",
    "a small cat rests on a rug",
]
CANDIDATES = [
    "a cat sits on a mat",
    "a cat on a mat",
    "a dog runs in the park",
]


def main():
    for cand in CANDIDATES:
        print(f"  {cand!r:<28} cider {cider(cand, REFERENCES):.4f}")
    print("corpus cider:",
          round(corpus_cider(CANDIDATES, [REFERENCES] * len(CANDIDATES)), 4))
    return cider(CANDIDATES[0], REFERENCES)


if __name__ == "__main__":
    main()
