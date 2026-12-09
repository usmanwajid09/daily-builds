"""Demo: Haralick features distinguish smooth, checkerboard and random textures."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from haralick_features.haralick import compute_features


def make_textures(size=64, seed=1):
    """Three float [0, 1] textures with similar histograms, different structure."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:size, 0:size]
    smooth = np.tile(np.linspace(0, 1, size), (size, 1))
    checker = ((rows // 4 + cols // 4) % 2).astype(np.float64)
    random = rng.random((size, size))
    return {"smooth gradient": smooth, "checkerboard": checker, "random noise": random}


def main():
    results = {}
    for name, image in make_textures().items():
        features = compute_features(image, levels=16)
        results[name] = features
        print(f"{name}: contrast={features['contrast']:.2f}, "
              f"homogeneity={features['homogeneity']:.3f}, "
              f"energy={features['energy']:.3f}, "
              f"correlation={features['correlation']:.3f}, "
              f"entropy={features['entropy']:.2f} bits")
    return results


if __name__ == "__main__":
    main()
