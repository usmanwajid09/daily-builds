"""Demo: Laplacian sharpening on a synthetic image.

Builds a 64x64 image (bright disc + bright rectangle), blurs it with a
hand-rolled 5x5 Gaussian kernel, then sharpens the blurred image with
the Laplacian operator and prints the PSNR against the sharp original
before and after sharpening, plus a sharpness score.
"""

import os
import sys

import numpy as np

# Allow running as `python laplacian_sharpening/demo.py` from any cwd.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from laplacian_sharpening.laplacian_sharpening import (
    laplacian_sharpen,
    mean_abs_laplacian,
    psnr,
)


def make_test_image(height=64, width=64):
    """Bright disc + bright rectangle on a dark background."""
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width), dtype=np.float64)
    image[(yy - 20) ** 2 + (xx - 20) ** 2 <= 10 ** 2] = 200.0
    image[40:55, 40:58] = 180.0
    return image


def gaussian_blur(image, sigma=1.5):
    """Blur with a hand-rolled 5x5 Gaussian kernel (replicate padding)."""
    radius = 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel_1d = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    kernel_1d /= kernel_1d.sum()
    kernel = np.outer(kernel_1d, kernel_1d)
    padded = np.pad(image, radius, mode="edge")
    out = np.zeros_like(image)
    for dy in range(5):
        for dx in range(5):
            out += kernel[dy, dx] * padded[dy : dy + image.shape[0], dx : dx + image.shape[1]]
    return out


def main():
    sharp = make_test_image()
    blurred = gaussian_blur(sharp)
    sharpened = laplacian_sharpen(blurred, strength=1.0, kernel="8-neighbour")
    print(f"Image size: {sharp.shape[0]}x{sharp.shape[1]}")
    print(f"PSNR blurred vs sharp:   {psnr(sharp, blurred):.2f} dB")
    print(f"PSNR sharpened vs sharp: {psnr(sharp, sharpened):.2f} dB")
    print(f"Mean |Laplacian| blurred:   {mean_abs_laplacian(blurred):.3f}")
    print(f"Mean |Laplacian| sharpened: {mean_abs_laplacian(sharpened):.3f}")
    print(f"Sharpened range: [{sharpened.min():.1f}, {sharpened.max():.1f}]")
    # RGB path: same pipeline on a 3-channel copy.
    rgb = np.stack([sharp, sharp * 0.8, sharp * 0.6], axis=2)
    rgb_sharp = laplacian_sharpen(rgb, strength=0.8)
    print(f"RGB sharpened shape: {rgb_sharp.shape}, range: [{rgb_sharp.min():.1f}, {rgb_sharp.max():.1f}]")


if __name__ == "__main__":
    main()
