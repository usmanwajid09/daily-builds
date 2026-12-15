import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: alpha-trimmed mean vs mixed Gaussian + impulse noise.

Builds a 64x64 synthetic scene (dark background, bright rectangle and
disc), adds Gaussian noise (sigma 12) *and* 10% salt-and-pepper, then
prints MSE/PSNR against the clean scene before and after a 5x5
alpha-trimmed mean filter with d=8 (4 lowest + 4 highest of each
25-value window discarded).
"""

import numpy as np

from alpha_trimmed_mean_filter.alpha_trimmed_mean_filter import (
    alpha_trimmed_mean_filter,
)

def make_clean_image(height=64, width=64):
    """Return a synthetic scene: 70 background, 190 rectangle, 140 disc."""
    image = np.full((height, width), 70.0)
    image[10:34, 8:36] = 190.0
    yy, xx = np.mgrid[0:height, 0:width]
    image[(yy - 44) ** 2 + (xx - 44) ** 2 <= 13 ** 2] = 140.0
    return image

def add_mixed_noise(image, sigma=12.0, density=0.10, seed=0):
    """Return a copy with Gaussian noise plus salt-and-pepper impulses."""
    rng = np.random.default_rng(seed)
    noisy = np.clip(image + rng.normal(0.0, sigma, image.shape), 0, 255)
    mask = rng.random(image.shape)
    noisy[mask < density / 2] = 0.0
    noisy[(mask >= density / 2) & (mask < density)] = 255.0
    return noisy

def psnr(reference, image):
    mse = float(np.mean((reference - image) ** 2))
    return mse, 10.0 * np.log10(255.0 ** 2 / mse)

def main():
    clean = make_clean_image()
    noisy = add_mixed_noise(clean, sigma=12.0, density=0.10, seed=0)
    filtered = alpha_trimmed_mean_filter(noisy, kernel_size=5, d=8)
    mse_before, psnr_before = psnr(clean, noisy)
    mse_after, psnr_after = psnr(clean, filtered)
    print(f"image: {clean.shape[0]}x{clean.shape[1]} grayscale, "
          f"Gaussian sigma=12 + 10% salt-and-pepper")
    print(f"before: MSE={mse_before:.1f}  PSNR={psnr_before:.2f} dB")
    print(f"after alpha-trimmed mean (5x5, d=8): MSE={mse_after:.1f}  "
          f"PSNR={psnr_after:.2f} dB")
    print(f"PSNR gain: {psnr_after - psnr_before:.2f} dB")
    return filtered

if __name__ == "__main__":
    main()
