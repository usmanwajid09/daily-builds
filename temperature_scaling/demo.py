"""Demo: fix an over-confident classifier with temperature scaling."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from temperature_scaling.temperature_scaling import calibrate, softmax


def main():
    rng = np.random.default_rng(42)
    n, classes = 2000, 5
    # "True" log-probabilities, labels sampled from them...
    true_logits = rng.normal(0, 1.5, size=(n, classes))
    probs = softmax(true_logits)
    labels = np.array([rng.choice(classes, p=p) for p in probs])
    # ...but the deployed model reports logits scaled up 3x, so it is
    # far more confident than its accuracy justifies.
    overconfident = true_logits * 3.0

    result = calibrate(overconfident, labels)
    print(f"{n} samples, {classes} classes, accuracy "
          f"{result['accuracy']:.3f} (unchanged by scaling)")
    print(f"learned temperature T = {result['temperature']:.3f} "
          f"(true inflation was 3.0)")
    print(f"NLL: {result['nll_before']:.4f} -> {result['nll_after']:.4f}")
    print(f"ECE: {result['ece_before']:.4f} -> {result['ece_after']:.4f}")
    conf_before = softmax(overconfident).max(axis=1).mean()
    conf_after = softmax(overconfident,
                         result["temperature"]).max(axis=1).mean()
    print(f"mean confidence: {conf_before:.3f} -> {conf_after:.3f} "
          f"(accuracy {result['accuracy']:.3f})")


if __name__ == "__main__":
    main()
