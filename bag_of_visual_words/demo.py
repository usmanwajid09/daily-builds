"""Demo: BoVW classifies striped vs checkerboard synthetic textures."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bag_of_visual_words.bovw import BoVWClassifier


def make_stripes(seed, size=48):
    rng = np.random.default_rng(seed)
    cols = np.arange(size)[None, :]
    base = np.where((cols // 6) % 2 == 0, 220.0, 40.0)
    return np.clip(np.repeat(base, size, axis=0) + rng.normal(0, 8, (size, size)), 0, 255)


def make_checker(seed, size=48):
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:size, 0:size]
    base = np.where((rows // 6 + cols // 6) % 2 == 0, 220.0, 40.0)
    return np.clip(base + rng.normal(0, 8, (size, size)), 0, 255)


def main():
    train = [make_stripes(s) for s in range(6)] + [make_checker(s) for s in range(6)]
    labels = ["stripes"] * 6 + ["checker"] * 6
    test = [make_stripes(100), make_checker(100), make_stripes(101), make_checker(101)]
    truth = ["stripes", "checker", "stripes", "checker"]
    clf = BoVWClassifier(k=12, patch_size=8, seed=0).fit(train, labels)
    predicted = clf.predict(test)
    correct = sum(p == t for p, t in zip(predicted, truth))
    print(f"codebook: {clf.codebook_.shape[0]} visual words, trained on {len(train)} images")
    print(f"predictions: {predicted} (truth {truth})")
    print(f"accuracy: {correct}/{len(truth)} = {correct / len(truth):.2f}")
    return predicted


if __name__ == "__main__":
    main()
