"""Demo: CLAHE rescues local detail in a washed-out image."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from clahe_equalization.clahe_equalization import clahe, histogram_equalization


def stats(name, img):
    local = np.abs(np.diff(img, axis=1)).mean()
    print(f"{name:22s} min={img.min():.3f} max={img.max():.3f} "
          f"std={img.std():.3f} local-contrast={local:.4f}")


def main():
    # Washed-out image: everything squeezed into [0.35, 0.60], with a
    # slightly darker square hiding in the middle.
    rng = np.random.default_rng(3)
    img = 0.35 + 0.25 * np.linspace(0, 1, 128)[None, :].repeat(128, axis=0)
    img[48:80, 48:80] -= 0.06
    img = np.clip(img + rng.normal(0, 0.005, img.shape), 0, 1)

    stats("original", img)
    stats("global equalisation", histogram_equalization(img))
    enhanced = clahe(img, tile_grid=(4, 4), clip_limit=4.0)
    stats("CLAHE (4x4, clip 4)", enhanced)
    stats("CLAHE (8x8, clip 10)", clahe(img, tile_grid=(8, 8), clip_limit=10.0))
    print(f"\ndark patch vs surround at row 64: "
          f"{img[64, 64]:.3f} vs {img[64, 16]:.3f} -> "
          f"{enhanced[64, 64]:.3f} vs {enhanced[64, 16]:.3f} after CLAHE")


if __name__ == "__main__":
    main()
