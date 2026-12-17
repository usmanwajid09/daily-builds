"""Demo: grapheme-to-phoneme mapping and phoneme frequencies."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phoneme_counter.phoneme_counter import (
    analyze_text,
    compare_words,
    grapheme_to_phonemes,
)

WORDS = ["ship", "phone", "cheese", "night", "queen", "city", "box"]
TEXT = "the quick brown fox jumps over the lazy dog"


def main():
    for word in WORDS:
        print(f"{word:<7} -> {' '.join(grapheme_to_phonemes(word))}")
    comparison = compare_words("ship", "chip")
    print(f"\nship vs chip: shared {comparison['shared']}, "
          f"jaccard {comparison['jaccard']:.2f}")
    stats = analyze_text(TEXT)
    print(f"Text: {stats['word_count']} words, "
          f"{stats['total_phonemes']} phonemes, "
          f"most common {stats['most_common_phoneme']}, "
          f"top 5 {stats['frequency'][:5]}")


if __name__ == "__main__":
    main()
