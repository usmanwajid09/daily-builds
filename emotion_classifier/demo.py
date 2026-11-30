"""Demo: train the emotion classifier and test it.

Trains on the built-in 20-sentence training set, reports accuracy on
the 8 held-out test sentences, then classifies four sample sentences.
"""

import os
import sys

# Allow running as a plain script (`python emotion_classifier/demo.py`):
# make the repo root importable so `emotion_classifier` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from emotion_classifier.model import (
    TEST_SET,
    TRAIN_SET,
    evaluate,
    train_default,
)

SAMPLES = [
    "I am so happy and thrilled about this wonderful news",
    "He shouted in rage, furious and mad at the insult",
    "Tears fell as I felt sad and lonely all night",
    "I was scared and trembling in the dark, afraid and nervous",
]


def main():
    clf = train_default()
    accuracy = evaluate()
    print(f"training sentences: {len(TRAIN_SET)}")
    print(f"held-out test sentences: {len(TEST_SET)}")
    print(f"held-out accuracy: {accuracy:.2%}")
    for text in SAMPLES:
        label = clf.predict(text)
        proba = clf.predict_proba(text)
        print(f"{label:<8} p={proba[label]:.3f}  {text!r}")
    return accuracy


if __name__ == "__main__":
    main()
