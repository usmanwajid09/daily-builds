"""Demo: WER and alignment for a speech-recognition style example."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wer_calculator.wer import alignment, wer, wer_details

REFERENCE = "the quick brown fox jumps over the lazy dog"
HYPOTHESIS = "the quick brown fix jump over lazy dog today"


def main():
    print(f"reference:  {REFERENCE}")
    print(f"hypothesis: {HYPOTHESIS}")
    for op, ref_tok, hyp_tok in alignment(REFERENCE, HYPOTHESIS):
        print(f"  {op:<13} {ref_tok or '-':<8} {hyp_tok or '-'}")
    details = wer_details(REFERENCE, HYPOTHESIS)
    print(f"WER {details['wer']:.4f} "
          f"({details['substitutions']} sub, {details['deletions']} del, "
          f"{details['insertions']} ins / {details['reference_length']} words)")
    print("perfect transcript WER:", wer(REFERENCE, REFERENCE))
    return details["wer"]


if __name__ == "__main__":
    main()
