"""Demo: toxicity classification of sample comments."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toxicity_classifier.model import ToxicityClassifier, DEFAULT_TRAIN_DATA

SAMPLES = [
    ("you are a stupid idiot", "toxic"),
    ("i will kill you", "toxic"),
    ("this is a damn stupid idea", "toxic"),
    ("thank you for the great help", "non-toxic"),
    ("great work on the project team", "non-toxic"),
    ("have a lovely day", "non-toxic"),
]


def main():
    clf = ToxicityClassifier.with_default_data()
    correct = 0
    for text, expected in SAMPLES:
        result = clf.predict(text)
        ok = result["label"] == expected
        correct += ok
        print("Text: %r" % text)
        print("  Label: %s (toxic prob: %.4f, severity: %.4f)"
              % (result["label"], result["toxic_probability"], result["severity"]))
        print("  Categories: insult=%s profanity=%s threat=%s"
              % (result["categories"]["insult"],
                 result["categories"]["profanity"],
                 result["categories"]["threat"]))
        print("  Matched words: %s  (expected %s) %s"
              % (result["matched_words"] or "none", expected,
                 "OK" if ok else "WRONG"))
        print()
    print("Accuracy on %d samples: %d/%d = %.3f"
          % (len(SAMPLES), correct, len(SAMPLES), correct / len(SAMPLES)))
    # Training-set accuracy as a sanity check.
    train_correct = sum(
        clf.predict(text)["label"] == label
        for text, label in DEFAULT_TRAIN_DATA)
    print("Training-set accuracy: %d/%d = %.3f"
          % (train_correct, len(DEFAULT_TRAIN_DATA),
             train_correct / len(DEFAULT_TRAIN_DATA)))


if __name__ == "__main__":
    main()
