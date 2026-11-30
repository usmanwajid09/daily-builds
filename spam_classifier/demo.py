"""Demo: train the Naive Bayes spam classifier and test it.

Trains on the built-in 16-message training set, reports accuracy on
the 8 held-out test messages, then classifies two sample messages.
"""

import os
import sys

# Allow running as a plain script (`python spam_classifier/demo.py`):
# make the repo root importable so `spam_classifier` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spam_classifier.model import TEST_SET, TRAIN_SET, evaluate, train_default

SAMPLE_SPAM = "Congratulations! Claim your free cash prize now"
SAMPLE_HAM = "See you at the meeting tomorrow morning"


def main():
    clf = train_default()
    accuracy = evaluate()
    print(f"training messages: {len(TRAIN_SET)}")
    print(f"held-out test messages: {len(TEST_SET)}")
    print(f"held-out accuracy: {accuracy:.2%}")
    for message in (SAMPLE_SPAM, SAMPLE_HAM):
        label = clf.predict(message)
        proba = clf.predict_proba(message)
        print(f"{label:>4}  p(spam)={proba['spam']:.3f}  {message!r}")
    return accuracy


if __name__ == "__main__":
    main()
