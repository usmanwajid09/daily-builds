"""Demo: lemmatize individual words and a full sentence.

Shows irregular forms, plural and verb-suffix rules, and the words the
lemmatizer deliberately leaves alone.
"""

import os
import sys

# Allow running as a plain script (`python lemmatizer_simple/demo.py`):
# make the repo root importable so `lemmatizer_simple` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lemmatizer_simple.lemmatizer import lemmatize, lemmatize_sentence

WORDS = [
    "children", "running", "studies", "watches", "boxes", "went",
    "better", "making", "stopped", "tried", "dogs", "bus", "series",
]
SENTENCE = "The children were running and studying while the dogs watched."


def main():
    print("Word lemmas:")
    for word in WORDS:
        print(f"  {word:<10} -> {lemmatize(word)}")
    print()
    print(f"Sentence: {SENTENCE}")
    print(f"Lemmatized: {lemmatize_sentence(SENTENCE)}")


if __name__ == "__main__":
    main()
