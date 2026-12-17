"""Demo: consonant clusters from easy words to 'strengths'."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from consonant_cluster_analyzer.consonant_cluster_analyzer import (
    analyze_text,
    analyze_word,
)

WORDS = ["banana", "street", "splash", "strengths", "rhythm", "twelfths"]
TEXT = ("the street splash strengths and twelfths made the "
        "strong students struggle")


def main():
    for word in WORDS:
        profile = analyze_word(word)
        clusters = ", ".join(
            f"{c['cluster']}({c['position']})" for c in profile["clusters"]
        ) or "none"
        print(f"{word:<10} clusters: {clusters:<28} "
              f"max={profile['max_cluster_length']} "
              f"pronounceability={profile['pronounceability']:.2f}")
    stats = analyze_text(TEXT)
    print(f"\nText: {stats['word_count']} words, "
          f"{stats['total_clusters']} clusters, "
          f"most common {stats['most_common_cluster']}, "
          f"max cluster length {stats['max_cluster_length']}, "
          f"hardest word {stats['hardest_word']!r} "
          f"({stats['hardest_word_score']:.2f})")


if __name__ == "__main__":
    main()
