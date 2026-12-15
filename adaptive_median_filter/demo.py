import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: adaptive median vs dense salt-and-pepper noise.

Builds a 64x64 synthetic scene (dark background, bright rectangle and
disc), corrupts 25% of the pixels with salt-and-pepper impulses -- dense
enough to overwhelm a fixed 3x3 median -- and prints MSE/PSNR against
the clean scene before and after filtering (max window 7x7).
"""

import numpy as np

from adaptive_median_filter.adaptive_median_filter import (
    adaptive_median_filter,
)

def make_clean_image(height=64, width=64):
    """Return a synthetic scene: 70 background, 190 rectangle, 140 disc."""
    image = np.full((height, width), 70.0)
    image[10:34, 8:36] = 190.0
    yy, xx = np.mgrid[0:height, 0:width]
    image[(yy - 44) ** 2 + (xx - 44) ** 2 <= 13 ** 2] = 140.0
    return image

def add_salt_and_pepper(image, density=0.25, seed=0):
    """Return a copy with ``density`` of pixels set to 0 or 255."""
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    mask = rng.random(image.shape)
    noisy[mask < density / 2] = 0.0
    noisy[(mask >= density / 2) & (mask < density)] = 255.0
    return noisy

def psnr(reference, image):
    mse = float(np.mean((reference - image) ** 2))
    return mse, 10.0 * np.log10(255.0 ** 2 / mse)

def main():
    clean = make_clean_image()
    noisy = add_salt_and_pepper(clean, density=0.25, seed=0)
    filtered = adaptive_median_filter(noisy, max_size=7)
    corrupted = int(np.count_nonzero(noisy != clean))
    mse_before, psnr_before = psnr(clean, noisy)
    mse_after, psnr_after = psnr(clean, filtered)
    print(f"image: {clean.shape[0]}x{clean.shape[1]} grayscale, "
          f"{corrupted} of {clean.size} pixels corrupted (25% impulse)")
    print(f"before: MSE={mse_before:.1f}  PSNR={psnr_before:.2f} dB")
    print(f"after adaptive median (max 7x7): MSE={mse_after:.1f}  "
          f"PSNR={psnr_after:.2f} dB")
    print(f"PSNR gain: {psnr_after - psnr_before:.2f} dB")
    return filtered

if __name__ == "__main__":
    main()
