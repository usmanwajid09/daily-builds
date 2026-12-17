"""Demo: segmenting words with prefixes, suffixes and spelling repairs."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from morpheme_segmenter.morpheme_segmenter import morpheme_stats, segment_word

WORDS = ["unhappy", "running", "stopped", "making", "studies",
         "teachers", "unhappiness", "preview", "boxes", "king"]
TEXT = ("the unhappy teachers were running and previewing "
        "the studies boxes")


def main():
    for word in WORDS:
        print(f"{word:<12} -> {' + '.join(segment_word(word))}")
    stats = morpheme_stats(TEXT)
    print(f"\nText: {stats['word_count']} words, "
          f"{stats['total_morphemes']} morphemes "
          f"({stats['avg_morphemes_per_word']:.2f}/word), "
          f"common suffixes {stats['common_suffixes']}, "
          f"common prefixes {stats['common_prefixes']}")


if __name__ == "__main__":
    main()
