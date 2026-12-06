"""Demo: detect and correct a synthetic vignette.

Builds a 96x128 mostly-flat image (uniform ~180 with a few dark shapes
and mild noise), darkens its corners with a strong vignette
(strength 0.5), then detects and corrects it, printing the
corner-to-centre luminance ratio before and after correction plus the
maximum gain applied.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from vignetting_correction import (
    apply_vignette,
    correct_vignetting,
    detect_vignetting,
    estimate_vignette,
)


def make_flat_image(height=96, width=128, seed=0):
    """Uniform ~180 image with a few dark shapes and mild noise."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width), 180.0)
    # A few dark shapes so the scene is not perfectly uniform.
    image[20:40, 30:60] = 90.0    # dark rectangle
    image[60:80, 80:110] = 120.0  # grey rectangle
    yy, xx = np.mgrid[0:height, 0:width]
    image[(yy - 70) ** 2 + (xx - 25) ** 2 < 12 ** 2] = 60.0  # dark disc
    return np.clip(image + rng.normal(0.0, 3.0, size=image.shape), 0, 255)


def main():
    flat = make_flat_image()
    vignetted = apply_vignette(flat, strength=0.5)

    has_vig, ratio_before = detect_vignetting(vignetted)
    corrected = correct_vignetting(vignetted)
    _, ratio_after = detect_vignetting(corrected)
    gain = estimate_vignette(vignetted)

    print(f"Image size: {flat.shape[0]}x{flat.shape[1]}")
    print(f"Vignette detected: {has_vig}")
    print(f"Corner/centre ratio before correction: {ratio_before:.3f}")
    print(f"Corner/centre ratio after correction:  {ratio_after:.3f}")
    print(f"Max gain applied: {gain.max():.2f}")
    print(f"Gain at centre: {gain[flat.shape[0] // 2, flat.shape[1] // 2]:.2f}")
    print(f"Correction improved ratio by: {ratio_after - ratio_before:+.3f}")


if __name__ == "__main__":
    main()
