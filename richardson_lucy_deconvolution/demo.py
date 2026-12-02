"""Demo: Richardson-Lucy deconvolution on a synthetic image.

Builds a 64x64 image (bright disc + bright rectangle), blurs it with a
known Gaussian PSF, then runs Richardson-Lucy deconvolution and prints
the PSNR against the sharp original for the blurred image and after
5, 15 and 30 iterations, showing the recovery converging.
"""

import os
import sys

import numpy as np

# Allow running as `python richardson_lucy_deconvolution/demo.py` from any cwd.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from richardson_lucy_deconvolution.richardson_lucy_deconvolution import (
    apply_blur,
    make_gaussian_psf,
    psnr,
    richardson_lucy,
)


def make_test_image(height=64, width=64):
    """Bright disc + bright rectangle on a dark background."""
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width), dtype=np.float64)
    image[(yy - 20) ** 2 + (xx - 20) ** 2 <= 10 ** 2] = 200.0
    image[40:55, 40:58] = 180.0
    return image


def main():
    sharp = make_test_image()
    psf = make_gaussian_psf(size=15, sigma=2.0)
    blurred = apply_blur(sharp, psf)
    print(f"Image size: {sharp.shape[0]}x{sharp.shape[1]}, Gaussian PSF 15x15 sigma=2.0")
    print(f"PSNR blurred vs sharp: {psnr(sharp, blurred):.2f} dB")
    for iterations in (5, 15, 30):
        restored = richardson_lucy(blurred, psf, iterations=iterations)
        print(f"PSNR after {iterations:>2} RL iterations: {psnr(sharp, restored):.2f} dB")
    restored = richardson_lucy(blurred, psf, iterations=30)
    print(f"Restored range: [{restored.min():.1f}, {restored.max():.1f}] (sharp max {sharp.max():.1f})")


if __name__ == "__main__":
    main()
