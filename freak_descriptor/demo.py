"""Demo: FREAK descriptor matches a noisy copy, rejects a different patch."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from freak_descriptor.freak_descriptor import freak_descriptor, hamming_distance


def make_patch(seed=0, size=64):
    """A smooth random patch (low-frequency blobs), values in [0, 255]."""
    rng = np.random.default_rng(seed)
    coarse = rng.uniform(0, 255, size=(8, 8))
    patch = np.kron(coarse, np.ones((size // 8, size // 8)))
    for _ in range(6):  # box-blur the block edges away
        patch = (patch + np.roll(patch, 1, 0) + np.roll(patch, -1, 0)
                 + np.roll(patch, 1, 1) + np.roll(patch, -1, 1)) / 5.0
    return patch


def main():
    patch = make_patch(seed=0)
    rng = np.random.default_rng(1)
    noisy_brighter = patch * 1.1 + 15 + rng.normal(0, 2.0, patch.shape)
    different = make_patch(seed=7)
    desc = freak_descriptor(patch)
    d_noisy = hamming_distance(desc, freak_descriptor(noisy_brighter))
    d_diff = hamming_distance(desc, freak_descriptor(different))
    print(f"descriptor: {desc.size} bits, {int(desc.sum())} set")
    print(f"Hamming distance to noisy brighter copy: {d_noisy} / {desc.size}")
    print(f"Hamming distance to a different patch:   {d_diff} / {desc.size}")
    return d_noisy


if __name__ == "__main__":
    main()
