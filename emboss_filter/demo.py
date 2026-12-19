"""Demo: emboss_filter flat areas, step edge, and synthetic image."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from emboss_filter.emboss_filter import apply_emboss, make_test_image


def main():
    flat = np.full((32, 32, 3), 0.7)
    out = apply_emboss(flat)
    print(f"flat 0.7 image      -> emboss mean={out.mean():.4f} "
          f"std={out.std():.4f} (mid-gray, no edges)")

    bar = np.zeros((32, 32, 3))
    bar[:, 12:20] = 1.0  # bright vertical bar on black
    out = apply_emboss(bar)
    print(f"bright bar on black -> emboss min={out.min():.4f} "
          f"max={out.max():.4f} mean={out.mean():.4f} "
          f"(dark side + bright side at the bar edges)")

    image = make_test_image(64, 64)
    for strength in (0.5, 1.0, 2.0):
        out = apply_emboss(image, strength=strength)
        print(f"test image strength={strength:.1f} -> mean={out.mean():.4f} "
              f"std={out.std():.4f} range=[{out.min():.3f}, {out.max():.3f}]")


if __name__ == "__main__":
    main()
