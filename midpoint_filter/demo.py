import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: midpoint filter vs uniform noise (its home turf).

Builds a 64x64 synthetic scene (dark background, bright rectangle and
disc), adds uniform noise in [-40, 40] -- randomly distributed noise
is what the midpoint filter is for, and the midrange is a very
efficient estimator for a uniform distribution -- and prints MSE/PSNR
against the clean scene before and after 3x3 and 5x5 midpoint
filtering (the 5x5 gains less: bigger windows blur the scene edges).
A final line shows the failure mode: salt-and-pepper noise, where
every window's extremes are 0 and 255 and the output collapses
toward 127.5.
"""

import numpy as np

from midpoint_filter.midpoint_filter import midpoint_filter


def make_clean_image(height=64, width=64):
    """Return a synthetic scene: 70 background, 190 rectangle, 140 disc."""
    image = np.full((height, width), 70.0)
    image[10:34, 8:36] = 190.0
    yy, xx = np.mgrid[0:height, 0:width]
    image[(yy - 44) ** 2 + (xx - 44) ** 2 <= 13 ** 2] = 140.0
    return image


def add_uniform_noise(image, amplitude=40.0, seed=0):
    """Return a clipped copy with uniform noise in [-amplitude, amplitude]."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(-amplitude, amplitude, image.shape)
    return np.clip(image + noise, 0.0, 255.0)


def add_salt_and_pepper(image, density=0.10, seed=0):
    """Return a copy with ``density`` of pixels set to 0 or 255."""
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    mask = rng.random(image.shape)
    noisy[mask < density / 2.0] = 0.0
    noisy[(mask >= density / 2.0) & (mask < density)] = 255.0
    return noisy


def psnr(reference, image):
    mse = float(np.mean((reference - image) ** 2))
    return mse, 10.0 * np.log10(255.0 ** 2 / mse)


def main():
    clean = make_clean_image()
    noisy = add_uniform_noise(clean, amplitude=40.0, seed=0)
    mse_before, psnr_before = psnr(clean, noisy)
    print(f"image: {clean.shape[0]}x{clean.shape[1]} grayscale, "
          f"uniform noise in [-40, 40]")
    print(f"before: MSE={mse_before:.1f}  PSNR={psnr_before:.2f} dB")
    for kernel_size in (3, 5):
        filtered = midpoint_filter(noisy, kernel_size=kernel_size)
        mse_after, psnr_after = psnr(clean, filtered)
        print(f"after midpoint ({kernel_size}x{kernel_size}): "
              f"MSE={mse_after:.1f}  PSNR={psnr_after:.2f} dB  "
              f"(gain {psnr_after - psnr_before:+.2f} dB)")

    impulse = add_salt_and_pepper(clean, density=0.10, seed=0)
    filtered = midpoint_filter(impulse, kernel_size=3)
    _, psnr_impulse = psnr(clean, filtered)
    print(f"same filter on 10% salt-and-pepper instead: "
          f"PSNR={psnr_impulse:.2f} dB (extremes become 0/255, so "
          f"windows collapse toward 127.5 -- use a median filter there)")
    return filtered


if __name__ == "__main__":
    main()
