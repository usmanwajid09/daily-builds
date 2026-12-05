"""Demo: SSIM / PSNR / MS-SSIM on a synthetic image.

Builds a 128x128 grayscale image (disc + gradient + checkerboard),
then compares it against an identical copy, a noisy copy and a
blurred copy. Runs standalone from any directory.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from ssim_metric.ssim import compare_images


def make_test_image(size=128):
    """Synthetic grayscale image: disc + gradient + checkerboard."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    image = np.zeros((size, size), dtype=np.float64)
    # Horizontal gradient background.
    image += (xx / (size - 1.0)) * 120.0
    # Bright disc in the centre.
    centre = size // 2
    radius = size // 4
    disc = (xx - centre) ** 2 + (yy - centre) ** 2 <= radius ** 2
    image[disc] = 220.0
    # Checkerboard patch in the top-left corner.
    patch = size // 4
    checker = ((xx[:patch, :patch] // 8) + (yy[:patch, :patch] // 8)) % 2
    image[:patch, :patch] = np.where(checker == 0, 40.0, 200.0)
    return image


def box_blur(image, size=5):
    """Simple box blur (numpy only) via a separable uniform filter."""
    kernel = np.ones(size, dtype=np.float64) / size
    pad = size // 2
    padded = np.pad(image, ((0, 0), (pad, pad)), mode="reflect")
    out = np.zeros_like(image, dtype=np.float64)
    for i, w in enumerate(kernel):
        out += w * padded[:, i:i + image.shape[1]]
    padded = np.pad(out, ((pad, pad), (0, 0)), mode="reflect")
    result = np.zeros_like(image, dtype=np.float64)
    for i, w in enumerate(kernel):
        result += w * padded[i:i + image.shape[0], :]
    return result


def main():
    image = make_test_image(128)
    rng = np.random.default_rng(42)
    noisy = np.clip(image + rng.normal(0.0, 15.0, image.shape), 0, 255)
    blurred = box_blur(image, size=5)

    for name, other in [
        ("identical", image),
        ("noisy (sigma=15)", noisy),
        ("blurred (5x5 box)", blurred),
    ]:
        result = compare_images(image, other)
        psnr_str = "inf" if np.isinf(result["psnr"]) else f"{result['psnr']:.2f}"
        print(f"{name:20s} SSIM={result['ssim']:.4f}  "
              f"PSNR={psnr_str} dB  MS-SSIM={result['msssim']:.4f}")


if __name__ == "__main__":
    main()
