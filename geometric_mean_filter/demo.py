import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: geometric mean vs Gaussian noise.

Builds a 64x64 synthetic scene (dark background, bright rectangle and
disc), adds Gaussian noise (sigma 18), and prints MSE/PSNR against the
clean scene before and after a 3x3 geometric mean filter. (No impulse
noise here: a single pepper 0 would zero every window it touches --
see the module docstring.)
"""

import numpy as np

from geometric_mean_filter.geometric_mean_filter import (
    geometric_mean_filter,
)

def make_clean_image(height=64, width=64):
    """Return a synthetic scene: 70 background, 190 rectangle, 140 disc."""
    image = np.full((height, width), 70.0)
    image[10:34, 8:36] = 190.0
    yy, xx = np.mgrid[0:height, 0:width]
    image[(yy - 44) ** 2 + (xx - 44) ** 2 <= 13 ** 2] = 140.0
    return image

def add_gaussian_noise(image, sigma=18.0, seed=0):
    """Return a copy with Gaussian noise, clipped to [1, 255]."""
    rng = np.random.default_rng(seed)
    return np.clip(image + rng.normal(0.0, sigma, image.shape), 1, 255)

def psnr(reference, image):
    mse = float(np.mean((reference - image) ** 2))
    return mse, 10.0 * np.log10(255.0 ** 2 / mse)

def main():
    clean = make_clean_image()
    noisy = add_gaussian_noise(clean, sigma=18.0, seed=0)
    filtered = geometric_mean_filter(noisy, kernel_size=3)
    mse_before, psnr_before = psnr(clean, noisy)
    mse_after, psnr_after = psnr(clean, filtered)
    print(f"image: {clean.shape[0]}x{clean.shape[1]} grayscale, "
          f"Gaussian sigma=18")
    print(f"before: MSE={mse_before:.1f}  PSNR={psnr_before:.2f} dB")
    print(f"after geometric mean (3x3): MSE={mse_after:.1f}  "
          f"PSNR={psnr_after:.2f} dB")
    print(f"PSNR gain: {psnr_after - psnr_before:.2f} dB")
    return filtered

if __name__ == "__main__":
    main()
