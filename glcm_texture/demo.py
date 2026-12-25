"""Demo: GLCM features for smooth, checkerboard and noisy textures."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from glcm_texture.glcm_texture import texture_features


def main():
    rng = np.random.default_rng(1)
    smooth = np.tile(np.linspace(0, 1, 32), (32, 1))
    checker = (np.indices((32, 32)).sum(axis=0) % 2).astype(float)
    noise = rng.random((32, 32))
    for name, img in [("smooth gradient", smooth), ("checkerboard", checker),
                      ("random noise", noise)]:
        f = texture_features(img, levels=8)
        print(f"{name:16s} contrast={f['contrast']:.2f} homogeneity={f['homogeneity']:.3f} "
              f"energy={f['energy']:.3f} entropy={f['entropy']:.2f}")


if __name__ == "__main__":
    main()
