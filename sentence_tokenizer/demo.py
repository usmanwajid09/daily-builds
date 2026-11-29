"""Demo: sentence segmentation on text full of traps — abbreviations,
decimals, initialisms, ellipsis and quoted speech.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentence_tokenizer import tokenize, tokenize_with_spans

TEXT = (
    "Dr. Smith arrived at 9.30 a.m. on Jan. 5. He said, \"Meet me at 3.45 p.m.\" "
    "The price is $12.50, e.g. for two tickets. The U.S.A. team won! "
    "Wait... did you see that? Yes, I did."
)


def main():
    sentences = tokenize(TEXT)
    print("Input: %d chars, %d sentences" % (len(TEXT), len(sentences)))
    for i, sentence in enumerate(sentences, start=1):
        print("%d. %s" % (i, sentence))
    print()
    print("Spans (sentence, start, end):")
    for sentence, start, end in tokenize_with_spans(TEXT):
        print("  (%d, %d) %r" % (start, end, sentence))
        assert TEXT[start:end] == sentence, "span does not slice back to the sentence"
    print()
    print("Span check passed: every span slices back to its sentence.")


if __name__ == "__main__":
    main()
