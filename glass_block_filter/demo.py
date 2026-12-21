"""Demo: glass_block_filter displacement/frost sweep and determinism."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from glass_block_filter.glass_block_filter import (
    apply_glass_block,
    displacement_map,
    make_test_image,
)


def main():
    image = make_test_image(64, 64)
    print(f"image: 64x64x3 gradients+dark disc, mean={image.mean():.4f} "
          f"std={image.std():.4f}")
    dy, dx = displacement_map((64, 64), block_size=8, max_displacement=4,
                              seed=0)
    print(f"displacement map: dy in [{dy.min()}, {dy.max()}], "
          f"dx in [{dx.min()}, {dx.max()}], "
          f"mean |offset|={np.abs(dy).mean() + np.abs(dx).mean():.2f}px")
    for block_size, frost in ((8, 0.0), (8, 0.35), (8, 1.0), (16, 0.35)):
        out = apply_glass_block(image, block_size=block_size, frost=frost)
        print(f"block_size={block_size:2d} frost={frost:.2f}  "
              f"mean={out.mean():.4f}  std={out.std():.4f}  "
              f"mean |change|={np.abs(out - image).mean():.4f}")
    same = np.array_equal(apply_glass_block(image, seed=7),
                          apply_glass_block(image, seed=7))
    diff = np.abs(apply_glass_block(image, seed=7)
                  - apply_glass_block(image, seed=8)).mean()
    print(f"deterministic for fixed seed: {same}; "
          f"seed 7 vs 8 mean |diff|={diff:.4f}")


if __name__ == "__main__":
    main()
