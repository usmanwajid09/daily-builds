"""Demo: SPICE tuple-F1 scores for image-caption style candidates."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spice_score.spice_score import corpus_spice, parse_tuples, spice_score

REFERENCES = [
    "a small red cat sits on a mat",
    "a red cat on a rug",
]
CANDIDATES = [
    "a small red cat sits on a mat",
    "a cat on a mat",
    "a big dog runs in the park",
]


def main():
    print("reference tuples:", sorted(parse_tuples(REFERENCES[0])))
    for cand in CANDIDATES:
        print(f"  {cand!r:<34} spice {spice_score(cand, REFERENCES):.4f}")
    corpus = corpus_spice(CANDIDATES, [REFERENCES] * len(CANDIDATES))
    print("corpus spice:", round(corpus, 4))
    return corpus


if __name__ == "__main__":
    main()
