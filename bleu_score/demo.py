"""Demo: BLEU scores for a good and a bad candidate translation.

Compares a near-perfect translation and a poor one against the same
reference, then shows the corpus-level score over both sentences.
"""

import os
import sys

# Allow running as a plain script (`python bleu_score/demo.py`):
# make the repo root importable so `bleu_score` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bleu_score.bleu import corpus_bleu, sentence_bleu

REFERENCE = "the cat is on the mat"
GOOD_CANDIDATE = "the cat is on the mat"
BAD_CANDIDATE = "the the the the the the the"
OTHER_REFERENCE = "the dog runs in the park"
OTHER_CANDIDATE = "the dog runs in the park"


def main():
    print(f"Reference:        {REFERENCE!r}")
    good = sentence_bleu(GOOD_CANDIDATE, REFERENCE)
    bad = sentence_bleu(BAD_CANDIDATE, REFERENCE)
    print(f"Good candidate:   {GOOD_CANDIDATE!r}")
    print(f"  sentence BLEU:  {good:.4f}")
    print(f"Bad candidate:    {BAD_CANDIDATE!r}")
    print(f"  sentence BLEU:  {bad:.4f}")
    corpus = corpus_bleu(
        [GOOD_CANDIDATE, OTHER_CANDIDATE],
        [REFERENCE, OTHER_REFERENCE],
    )
    print(f"Corpus BLEU (both perfect sentences): {corpus:.4f}")
    short = sentence_bleu("the cat", REFERENCE)
    print(f'Short candidate "the cat": sentence BLEU {short:.4f} '
          "(brevity penalty applies)")


if __name__ == "__main__":
    main()
