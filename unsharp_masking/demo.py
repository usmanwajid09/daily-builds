"""Demo: sharpen a soft step edge and a colour patch, measure detail."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from unsharp_masking.unsharp_masking import gaussian_blur, unsharp_mask


def mean_gradient(image):
    return float(np.abs(np.diff(image, axis=1)).mean())


def main():
    # A hard vertical edge, softened by blur (like an out-of-focus shot).
    sharp = np.zeros((64, 64))
    sharp[:, 32:] = 0.85
    soft = gaussian_blur(sharp, radius=3)
    restored = unsharp_mask(soft, radius=3, amount=1.5)
    print(f"mean |horizontal gradient|: blurred {mean_gradient(soft):.4f} "
          f"-> sharpened {mean_gradient(restored):.4f} "
          f"(original edge {mean_gradient(sharp):.4f})")
    row = restored[32]
    print(f"edge profile around the step: "
          f"{[round(float(v), 3) for v in row[28:37]]}")
    print("(the undershoot before / overshoot past 0.85 is the classic "
          "unsharp halo)")

    # Colour image with a flat noisy patch: threshold spares the noise.
    rng = np.random.default_rng(0)
    colour = np.full((32, 32, 3), 0.5) + rng.normal(0, 0.01, (32, 32, 3))
    colour[:, 16:, 0] = 0.9  # red edge on the right half
    colour = np.clip(colour, 0, 1)
    plain = unsharp_mask(colour, radius=2, amount=2.0)
    guarded = unsharp_mask(colour, radius=2, amount=2.0, threshold=0.05)
    print(f"\nflat-patch change: no threshold "
          f"{np.abs(plain[:, :12] - colour[:, :12]).mean():.4f}, "
          f"threshold=0.05 "
          f"{np.abs(guarded[:, :12] - colour[:, :12]).mean():.4f}")
    print(f"sharpened shape {guarded.shape}, range "
          f"[{guarded.min():.3f}, {guarded.max():.3f}]")


if __name__ == "__main__":
    main()
