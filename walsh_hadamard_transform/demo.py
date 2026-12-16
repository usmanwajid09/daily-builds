import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""Demo: Walsh-Hadamard energy compaction on a smooth 64x64 scene.

Builds a smooth synthetic image (Gaussian blob plus a gentle ramp --
the kind of signal whose energy compacts into low-sequency Walsh
coefficients), transforms it, and for several keep-fractions prints
how much energy the largest coefficients hold and the PSNR of the
truncated reconstruction. A round-trip line confirms the transform is
exactly invertible when nothing is truncated.
"""

import numpy as np

from walsh_hadamard_transform.walsh_hadamard_transform import (
    energy_fraction,
    iwht2,
    psnr,
    reconstruct_with_fraction,
    wht2,
)


def make_smooth_image(size=64):
    """Return a smooth scene: ramp + Gaussian blob, scaled to [0, 255]."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    ramp = 60.0 + 0.8 * xx + 0.4 * yy
    blob = 130.0 * np.exp(-(((xx - 40) ** 2 + (yy - 24) ** 2)
                            / (2.0 * 11.0 ** 2)))
    return np.clip(ramp + blob, 0.0, 255.0)


def main():
    image = make_smooth_image(64)
    coeffs = wht2(image)
    round_trip_error = float(np.max(np.abs(iwht2(coeffs) - image)))
    print(f"image: {image.shape[0]}x{image.shape[1]} smooth scene, "
          f"{coeffs.size} coefficients")
    print(f"round trip iwht2(wht2(image)): max abs error "
          f"{round_trip_error:.2e}")
    print(f"largest |coefficient| (DC term): {abs(coeffs[0, 0]):.1f}, "
          f"median |coefficient|: {np.median(np.abs(coeffs)):.2f}")
    for keep_fraction in (0.01, 0.05, 0.10, 0.25):
        energy = energy_fraction(coeffs, keep_fraction)
        reconstructed = reconstruct_with_fraction(image, keep_fraction)
        kept = max(1, int(np.ceil(keep_fraction * coeffs.size)))
        print(f"keep {keep_fraction:5.0%} ({kept:4d} coeffs): "
              f"energy held {energy:6.2%}, reconstruction PSNR "
              f"{psnr(image, reconstructed):.2f} dB")
    return coeffs


if __name__ == "__main__":
    main()
