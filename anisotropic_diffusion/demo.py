"""Demo: Perona-Malik anisotropic diffusion denoising.

Builds a 64x64 image (bright disc + bright rectangle), adds Gaussian
noise (fixed seed), then denoises it with anisotropic diffusion and
prints the PSNR before and after, the noise level left in a flat
background patch, and the mean gradient kept on the disc edge (edges
should survive while flat-region noise is smoothed away).
"""

import os
import sys

import numpy as np

# Allow running as `python anisotropic_diffusion/demo.py` from any cwd.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from anisotropic_diffusion.anisotropic_diffusion import (
    anisotropic_diffusion,
    psnr,
)


def make_test_image(height=64, width=64):
    """Bright disc + bright rectangle on a dark background."""
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width), dtype=np.float64)
    image[(yy - 20) ** 2 + (xx - 20) ** 2 <= 10 ** 2] = 200.0
    image[40:55, 40:58] = 180.0
    return image


def edge_mask(height=64, width=64):
    """Ring of pixels just inside/outside the disc boundary."""
    yy, xx = np.mgrid[0:height, 0:width]
    dist = np.sqrt((yy - 20) ** 2 + (xx - 20) ** 2)
    return (dist >= 9) & (dist <= 11)


def main():
    rng = np.random.default_rng(42)
    clean = make_test_image()
    noisy = np.clip(clean + rng.normal(0.0, 15.0, clean.shape), 0, 255)
    denoised = anisotropic_diffusion(
        noisy, iterations=30, conductance=30.0, delta_t=0.15, mode="exponential"
    )
    print(f"Image size: {clean.shape[0]}x{clean.shape[1]}, noise sigma=15.0")
    print(f"PSNR noisy vs clean:    {psnr(clean, noisy):.2f} dB")
    print(f"PSNR denoised vs clean: {psnr(clean, denoised):.2f} dB")
    flat = (slice(0, 8), slice(0, 8))  # flat dark background corner
    print(f"Flat-region std noisy:    {noisy[flat].std():.2f}")
    print(f"Flat-region std denoised: {denoised[flat].std():.2f}")
    mask = edge_mask()
    grad_noisy = np.abs(np.gradient(noisy)[0]) + np.abs(np.gradient(noisy)[1])
    grad_denoised = np.abs(np.gradient(denoised)[0]) + np.abs(np.gradient(denoised)[1])
    print(f"Mean edge gradient noisy:    {grad_noisy[mask].mean():.2f}")
    print(f"Mean edge gradient denoised: {grad_denoised[mask].mean():.2f}")


if __name__ == "__main__":
    main()
