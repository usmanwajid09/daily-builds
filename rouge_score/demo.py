"""Demo: ROUGE scores for a good and a bad summary.

Scores a summary that keeps most of the reference content against one
that shares almost nothing with it.
"""

import os
import sys

# Allow running as a plain script (`python rouge_score/demo.py`):
# make the repo root importable so `rouge_score` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rouge_score.rouge import rouge_scores

REFERENCE = "the cat sat on the mat and slept all afternoon"
GOOD_SUMMARY = "the cat sat on the mat"
BAD_SUMMARY = "dogs bark loudly at night"


def _show(label, candidate):
    scores = rouge_scores(candidate, REFERENCE)
    print(f"{label}: {candidate!r}")
    for name, values in scores.items():
        print(f"  {name:<8} P={values['precision']:.4f} "
              f"R={values['recall']:.4f} F1={values['f1']:.4f}")


def main():
    print(f"Reference: {REFERENCE!r}")
    _show("Good summary", GOOD_SUMMARY)
    _show("Bad summary ", BAD_SUMMARY)


if __name__ == "__main__":
    main()
