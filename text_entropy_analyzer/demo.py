"""Demo: entropy of repetitive vs varied text."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from text_entropy_analyzer.text_entropy_analyzer import compare_texts

TEXTS = {
    "repetitive": "the the the the the the the the",
    "english": (
        "the quick brown fox jumps over the lazy dog while the "
        "watchful shepherd counts his sheep in the quiet valley"
    ),
    "varied": "zebra xylophone quartz jigsaw vortex fjord glyph waltz",
}


def main():
    for row in compare_texts(TEXTS):
        print(f"{row['name']:<12} char H={row['char_entropy']:.3f} bits "
              f"(max {row['char_max_entropy']:.3f}, "
              f"perplexity {row['char_perplexity']:.1f}, "
              f"redundancy {row['char_redundancy']:.2f})  "
              f"word H={row['word_entropy']:.3f} bits "
              f"({row['distinct_words']}/{row['length_words']} distinct words)")


if __name__ == "__main__":
    main()
