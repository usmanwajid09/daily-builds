"""Demo: Lancaster stemmer on varied words, compared with the raw forms."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stemmer_lancaster import stem, stem_text

WORDS = [
    "caresses",
    "ponies",
    "running",
    "hopping",
    "living",
    "lively",
    "relational",
    "maximum",
    "presumably",
    "provision",
    "generalization",
    "happiness",
    "connected",
    "connecting",
    "connection",
]

SENTENCE = "The living connections are maximizing happiness presumably"


def main():
    print("Lancaster stemmer demo (aggressive, Paice 1990)")
    print("=" * 55)
    print()
    print("Word -> stem:")
    for word in WORDS:
        print(f"  {word:<16} -> {stem(word)}")
    print()
    print(f"Sentence: {SENTENCE!r}")
    stemmed = stem_text(SENTENCE)
    print(f"Stemmed:  {stemmed!r}")
    raw_words = SENTENCE.split()
    print(
        f"Distinct raw words: {len(set(raw_words))} "
        f"-> distinct stems: {len(set(stemmed.split()))}"
    )


if __name__ == "__main__":
    main()
