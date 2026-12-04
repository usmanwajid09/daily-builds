"""Demo: classify chatbot messages into intents.

Trains on the built-in examples, reports training accuracy, then
classifies a few new messages with their top intent and confidence.
"""

import os
import sys

# Allow running as a plain script (`python intent_classifier/demo.py`):
# make the repo root importable so `intent_classifier` resolves.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from intent_classifier.classifier import TRAINING_DATA, train

SAMPLE_MESSAGES = [
    "hello there",
    "where is my package",
    "i want my money back please",
    "what time do you close today",
    "thanks, goodbye",
    "hi, can you track my delivery",
]


def main():
    classifier = train()
    texts, labels = [], []
    for intent, examples in TRAINING_DATA.items():
        texts.extend(examples)
        labels.extend([intent] * len(examples))
    print(f"Trained on {len(texts)} examples across "
          f"{len(TRAINING_DATA)} intents.")
    print(f"Training accuracy: {classifier.score(texts, labels):.3f}")
    print()
    for message in SAMPLE_MESSAGES:
        probs = classifier.predict_proba(message)
        best = max(probs, key=probs.get)
        print(f"{message!r:38} -> {best:<12} ({probs[best]:.2f})")


if __name__ == "__main__":
    main()
