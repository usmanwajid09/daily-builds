"""Demo: duotone_filter gradient mapping and gamma sweep."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from duotone_filter.duotone_filter import (
    apply_duotone,
    duotone_palette,
    luminance,
    make_test_image,
)


def main():
    shadow, highlight = (0.05, 0.1, 0.35), (0.98, 0.85, 0.55)
    print("palette (shadow -> highlight):")
    for colour in duotone_palette(5, shadow, highlight):
        print("  " + " ".join(f"{v:.3f}" for v in colour))

    image = make_test_image(64, 64)
    lum = luminance(image)
    print(f"image: 64x64x3 gradients+disc, mean={image.mean():.4f}, "
          f"luminance mean={lum.mean():.4f} range=[{lum.min():.3f}, {lum.max():.3f}]")
    for gamma in (0.5, 1.0, 2.0):
        out = apply_duotone(image, shadow, highlight, gamma=gamma)
        print(f"gamma={gamma:.1f}  mean RGB="
              f"({out[..., 0].mean():.4f}, {out[..., 1].mean():.4f}, "
              f"{out[..., 2].mean():.4f})  range=[{out.min():.3f}, {out.max():.3f}]")
    grey = apply_duotone(image, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    print(f"black->white duotone equals luminance: "
          f"max |diff|={np.abs(grey[..., 0] - lum).max():.2e}")


if __name__ == "__main__":
    main()
