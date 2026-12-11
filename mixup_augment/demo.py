"""Demo: mixup blends two shapes and their one-hot labels."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mixup_augment.mixup_augment import mixup_batch, mixup_pair


def make_shapes(shape=(32, 32)):
    """A filled square (class 0) and a filled circle (class 1)."""
    square = np.zeros(shape)
    square[8:24, 8:24] = 1.0
    y, x = np.mgrid[0:shape[0], 0:shape[1]]
    circle = (((x - 16) ** 2 + (y - 16) ** 2) <= 9 ** 2).astype(float)
    return square, circle


def main():
    square, circle = make_shapes()
    mixed, label, lam = mixup_pair(
        square, circle, [1.0, 0.0], [0.0, 1.0], alpha=0.2, seed=42)
    print(f"lambda sampled (alpha=0.2, seed=42): {lam:.3f}")
    print(f"mixed label: {np.round(label, 3)} (sums to {label.sum():.3f})")
    print(f"mixed image mean {mixed.mean():.3f} between square "
          f"{square.mean():.3f} and circle {circle.mean():.3f}")
    batch = np.stack([square, circle, square * 0.5, circle * 0.5])
    _, labels_a, labels_b, batch_lam = mixup_batch(
        batch, np.array([0, 1, 0, 1]), alpha=1.0, seed=0)
    print(f"batch lambda {batch_lam:.3f}, pairs {list(zip(labels_a, labels_b))}")
    return lam


if __name__ == "__main__":
    main()
