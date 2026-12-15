import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: harmonic mean vs salt noise (and why pepper breaks it).

Builds a 64x64 synthetic scene (dark background, bright rectangle and
disc), corrupts 10% of pixels with salt (255) only, and prints MSE/PSNR
against the clean scene before and after a 3x3 harmonic mean filter.
It also runs the same filter on 10% pepper-only noise to show the
failure mode: every window touching a 0 comes out 0.
"""

import numpy as np

from harmonic_mean_filter.harmonic_mean_filter import harmonic_mean_filter

def make_clean_image(height=64, width=64):
    """Return a synthetic scene: 70 background, 190 rectangle, 140 disc."""
    image = np.full((height, width), 70.0)
    image[10:34, 8:36] = 190.0
    yy, xx = np.mgrid[0:height, 0:width]
    image[(yy - 44) ** 2 + (xx - 44) ** 2 <= 13 ** 2] = 140.0
    return image

def add_impulse_noise(image, density=0.10, value=255.0, seed=0):
    """Return a copy with ``density`` of pixels set to ``value``."""
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    noisy[rng.random(image.shape) < density] = value
    return noisy

def psnr(reference, image):
    mse = float(np.mean((reference - image) ** 2))
    return mse, 10.0 * np.log10(255.0 ** 2 / mse)

def main():
    clean = make_clean_image()
    salted = add_impulse_noise(clean, density=0.10, value=255.0, seed=0)
    filtered = harmonic_mean_filter(salted, kernel_size=3)
    mse_before, psnr_before = psnr(clean, salted)
    mse_after, psnr_after = psnr(clean, filtered)
    print(f"image: {clean.shape[0]}x{clean.shape[1]} grayscale, 10% salt")
    print(f"before: MSE={mse_before:.1f}  PSNR={psnr_before:.2f} dB")
    print(f"after harmonic mean (3x3): MSE={mse_after:.1f}  "
          f"PSNR={psnr_after:.2f} dB")
    print(f"PSNR gain: {psnr_after - psnr_before:.2f} dB")

    peppered = add_impulse_noise(clean, density=0.10, value=0.0, seed=0)
    pepper_filtered = harmonic_mean_filter(peppered, kernel_size=3)
    _, psnr_pepper = psnr(clean, pepper_filtered)
    print(f"same filter on 10% pepper instead: PSNR={psnr_pepper:.2f} dB "
          f"(windows touching a 0 collapse to 0 -- use a positive-Q "
          f"contraharmonic or median filter for pepper)")
    return filtered

if __name__ == "__main__":
    main()
