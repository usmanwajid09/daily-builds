"""Demo: fruit ripeness classification on synthetic fruit images."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fruit_ripeness_classifier.model import FruitRipenessClassifier

# Base RGB colours per class (with small per-image jitter in the test set).
BASE_COLOURS = {
    "unripe": (60, 180, 60),
    "ripe": (205, 45, 40),
    "overripe": (140, 110, 70),
}


def make_fruit_image(base_colour, seed, size=60, noise=12):
    rng = np.random.default_rng(seed)
    base = np.array(base_colour, dtype=float)
    img = base + rng.normal(0, noise, size=(size, size, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    clf = FruitRipenessClassifier.with_default_data()
    correct = 0
    total = 0
    for label, colour in BASE_COLOURS.items():
        for i in range(3):
            img = make_fruit_image(colour, seed=100 + total)
            result = clf.predict(img)
            ok = result["label"] == label
            correct += ok
            total += 1
            print("%s fruit #%d: hue=%.1f sat=%.3f green/red=%.3f -> %s "
                  "(confidence %.2f) %s"
                  % (label, i + 1, result["features"][0],
                     result["features"][1], result["features"][2],
                     result["label"], result["confidence"],
                     "OK" if ok else "WRONG"))
    print()
    print("Accuracy on %d synthetic fruit images: %d/%d = %.3f"
          % (total, correct, total, correct / total))


if __name__ == "__main__":
    main()
