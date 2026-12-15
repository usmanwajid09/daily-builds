import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: contraharmonic mean -- Q sign picks salt or pepper.

Builds a 64x64 synthetic scene (dark background, bright rectangle and
disc) and shows both polarities: 10% pepper noise removed with Q=+1.5,
and 10% salt noise removed with Q=-1.5, printing MSE/PSNR against the
clean scene before and after each. It also shows the wrong-sign case
(Q=-1.5 on pepper) collapsing, which is why the sign matters.
"""

import numpy as np

from contraharmonic_mean_filter.contraharmonic_mean_filter import (
    contraharmonic_mean_filter,
)

def make_clean_image(height=64, width=64):
    """Return a synthetic scene: 70 background, 190 rectangle, 140 disc."""
    image = np.full((height, width), 70.0)
    image[10:34, 8:36] = 190.0
    yy, xx = np.mgrid[0:height, 0:width]
    image[(yy - 44) ** 2 + (xx - 44) ** 2 <= 13 ** 2] = 140.0
    return image

def add_impulse_noise(image, density=0.10, value=0.0, seed=0):
    """Return a copy with ``density`` of pixels set to ``value``."""
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    noisy[rng.random(image.shape) < density] = value
    return noisy

def psnr(reference, image):
    mse = float(np.mean((reference - image) ** 2))
    return mse, 10.0 * np.log10(255.0 ** 2 / mse)

def report(clean, noisy, filtered, label):
    mse_before, psnr_before = psnr(clean, noisy)
    mse_after, psnr_after = psnr(clean, filtered)
    print(f"{label}: MSE {mse_before:.1f} -> {mse_after:.1f}, "
          f"PSNR {psnr_before:.2f} -> {psnr_after:.2f} dB "
          f"(gain {psnr_after - psnr_before:.2f} dB)")

def main():
    clean = make_clean_image()
    print(f"image: {clean.shape[0]}x{clean.shape[1]} grayscale")

    peppered = add_impulse_noise(clean, density=0.10, value=0.0, seed=0)
    report(clean, peppered,
           contraharmonic_mean_filter(peppered, kernel_size=3, q=1.5),
           "10% pepper, Q=+1.5 (right sign)")

    salted = add_impulse_noise(clean, density=0.10, value=255.0, seed=0)
    report(clean, salted,
           contraharmonic_mean_filter(salted, kernel_size=3, q=-1.5),
           "10% salt,   Q=-1.5 (right sign)")

    report(clean, peppered,
           contraharmonic_mean_filter(peppered, kernel_size=3, q=-1.5),
           "10% pepper, Q=-1.5 (wrong sign)")
    return contraharmonic_mean_filter(peppered, kernel_size=3, q=1.5)

if __name__ == "__main__":
    main()
