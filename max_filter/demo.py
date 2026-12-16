import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: maximum filter vs pepper noise (and why salt spreads).

Builds a 64x64 synthetic scene (dark background, bright rectangle and
disc), corrupts 10% of pixels with pepper (0) only, and prints
MSE/PSNR against the clean scene before and after a 3x3 maximum
filter: dark impulses vanish, at the cost of bright regions growing
by one pixel. It also runs the same filter on 10% salt-only noise to
show the failure mode: every salt pixel spreads to a 3x3 block.
A colour line confirms per-channel filtering on an HxWx3 image.
"""

import numpy as np

from max_filter.max_filter import max_filter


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


def main():
    clean = make_clean_image()
    peppered = add_impulse_noise(clean, density=0.10, value=0.0, seed=0)
    filtered = max_filter(peppered, kernel_size=3)
    mse_before, psnr_before = psnr(clean, peppered)
    mse_after, psnr_after = psnr(clean, filtered)
    print(f"image: {clean.shape[0]}x{clean.shape[1]} grayscale, 10% pepper")
    print(f"before: MSE={mse_before:.1f}  PSNR={psnr_before:.2f} dB")
    print(f"after max filter (3x3): MSE={mse_after:.1f}  "
          f"PSNR={psnr_after:.2f} dB  (gain {psnr_after - psnr_before:+.2f} dB; "
          f"bright regions also dilate by 1 px)")

    salted = add_impulse_noise(clean, density=0.10, value=255.0, seed=0)
    salt_filtered = max_filter(salted, kernel_size=3)
    _, psnr_salt = psnr(clean, salt_filtered)
    print(f"same filter on 10% salt instead: PSNR={psnr_salt:.2f} dB "
          f"(each salt pixel spreads to a 3x3 block -- use a minimum "
          f"or median filter for salt)")

    colour = np.stack([clean, clean * 0.8, clean * 0.6], axis=2)
    colour_peppered = add_impulse_noise(
        colour[:, :, 0], density=0.10, value=0.0, seed=1)
    colour_noisy = colour.copy()
    colour_noisy[:, :, 0] = colour_peppered
    colour_filtered = max_filter(colour_noisy, kernel_size=3)
    print(f"colour HxWx3 input {colour.shape} -> output "
          f"{colour_filtered.shape}, channel-0 mean "
          f"{colour_noisy[:, :, 0].mean():.1f} -> "
          f"{colour_filtered[:, :, 0].mean():.1f} after filtering")
    return filtered


if __name__ == "__main__":
    main()
