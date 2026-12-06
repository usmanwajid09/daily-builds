"""Demo: super-resolve a synthetic 32x32 image from a 16x16 version.

Builds a 32x32 grayscale image (smooth gradient background, a bright
disc, a dark square and a diagonal step edge), downsamples it to 16x16
by 2x2 averaging, then restores it to 32x32 and compares plain bilinear
upsampling against back-projection super-resolution.

Run from anywhere:  python super_resolution_simple/demo.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from super_resolution_simple import psnr, super_resolve, upsample_bilinear


def make_test_image(size=32):
    """Synthetic 32x32 grayscale image: smooth shapes + sharp edges."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    # Smooth diagonal gradient background.
    image = 40.0 + 3.0 * xx + 2.0 * yy
    # Bright disc.
    disc = (xx - 11.0) ** 2 + (yy - 11.0) ** 2 <= 7.0 ** 2
    image[disc] = 220.0
    # Dark square.
    image[20:28, 20:28] = 25.0
    # Diagonal step edge: brighten the upper-right triangle.
    image[xx > yy + 4] += 60.0
    return np.clip(image, 0.0, 255.0)


def downsample_area(image, scale=2):
    """Downsample by 2x2 (or scale x scale) block averaging."""
    h, w = image.shape
    return image.reshape(h // scale, scale, w // scale, scale).mean(axis=(1, 3))


def main():
    original = make_test_image(32)
    low_res = downsample_area(original, 2)
    bilinear = upsample_bilinear(low_res, 2)
    restored = super_resolve(low_res, scale=2, iterations=2)

    psnr_bilinear = psnr(original, bilinear)
    psnr_restored = psnr(original, restored)

    print(f"original shape:    {original.shape}")
    print(f"low-res shape:     {low_res.shape}")
    print(f"restored shape:    {restored.shape}")
    print(f"bilinear PSNR:     {psnr_bilinear:.2f} dB")
    print(f"super-resolve PSNR: {psnr_restored:.2f} dB")
    print(f"improvement:       {psnr_restored - psnr_bilinear:+.2f} dB")
    print(f"restored range:    [{restored.min():.1f}, {restored.max():.1f}]")


if __name__ == "__main__":
    main()
