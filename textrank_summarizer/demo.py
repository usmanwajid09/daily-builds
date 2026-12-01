"""Demo: summarize the built-in multi-paragraph text with TextRank.

Prints the sentence count, the PageRank score of every sentence, and
the 3-sentence summary in original order.
"""

import os
import sys

# Allow running as a plain script (`python textrank_summarizer/demo.py`):
# make the repo root importable so `textrank_summarizer` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from textrank_summarizer.model import SAMPLE_TEXT, TextRankSummarizer


def main():
    summarizer = TextRankSummarizer(SAMPLE_TEXT)
    print(f"sentences: {summarizer.num_sentences}")
    print("PageRank scores (best first):")
    for sentence, score in summarizer.ranked_sentences():
        print(f"  {score:.4f}  {sentence[:72]}...")
    print("summary (top 3, original order):")
    for sentence in summarizer.summarize(3):
        print(f"  - {sentence}")
    return summarizer


if __name__ == "__main__":
    main()
