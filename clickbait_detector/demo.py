"""Demo: train the clickbait detector and classify fresh headlines.

Runs standalone from any directory.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clickbait_detector.detector import (
    CLICKBAIT,
    NOT_CLICKBAIT,
    evaluate,
    split_dataset,
    train,
)


def main():
    train_set, test_set = split_dataset()
    print("Clickbait Headline Detector (Naive Bayes, stdlib only)")
    print("=" * 60)
    print("Dataset: 50 headlines (25 clickbait / 25 not clickbait)")
    print("Train: %d headlines, Test: %d headlines (seed 42, 80/20 split)"
          % (len(train_set), len(test_set)))
    print()

    model = train()
    metrics = evaluate(model)
    print("Held-out test metrics:")
    print("  accuracy : %.3f" % metrics["accuracy"])
    print("  precision: %.3f" % metrics["precision"])
    print("  recall   : %.3f" % metrics["recall"])
    print("  confusion: TP=%d FP=%d FN=%d TN=%d (n=%d)"
          % (metrics["tp"], metrics["fp"], metrics["fn"],
             metrics["tn"], metrics["n"]))
    print()

    fresh = [
        "You Won't Believe How Cheap This House Is!",
        "10 Things Your Teacher Never Told You About Exams",
        "City Council Votes to Repair Bridge on Main Street",
        "Scientists Publish New Data on Ocean Temperatures",
        "The Shocking Secret Behind Your Favorite Snack",
        "Local School Wins Regional Science Competition",
    ]
    print("Fresh headlines:")
    for headline in fresh:
        probs = model.predict_proba(headline)
        label = model.predict(headline)
        tag = CLICKBAIT if label == CLICKBAIT else NOT_CLICKBAIT
        print("  [%s] %.2f  %s"
              % (tag, probs[CLICKBAIT], headline))


if __name__ == "__main__":
    main()
