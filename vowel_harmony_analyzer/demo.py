"""Demo: vowel harmony in Finnish/Turkish-style words vs mixed words."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vowel_harmony_analyzer.vowel_harmony_analyzer import (
    analyze_text,
    check_harmony,
)

WORDS = ["talossa", "kylässä", "kirja", "yö", "evler", "okul",
         "computer", "harmony", "banana", "synthesis", "olympiad"]


def main():
    for word in WORDS:
        result = check_harmony(word)
        verdict = "harmonious" if result["harmonious"] else "MIXED"
        print(f"{word:<10} vowels={''.join(result['vowels']) or '-':<6} "
              f"dominant={str(result['dominant']):<8} {verdict}")
    text = " ".join(WORDS)
    profile = analyze_text(text)
    print(f"\nHarmony score over {profile['words_with_vowels']} words: "
          f"{profile['harmony_score']:.2f} "
          f"(disharmonious: {', '.join(profile['disharmonious_words'])})")


if __name__ == "__main__":
    main()
