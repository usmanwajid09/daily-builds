"""Demo: intensity transforms on a synthetic low-contrast image.

Builds a 60x80 low-contrast image (a smooth ramp from 100 to 140
with a dark square and a bright disc, plus noise) and applies the
log, gamma and piecewise-linear contrast-stretch transforms plus
bit-plane slicing, printing the value range and spread before and
after each transform.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from intensity_transforms.model import (
    bit_plane,
    contrast_stretch,
    gamma_transform,
    log_transform,
)


def make_test_image(height=60, width=80, seed=0):
    """Return a synthetic low-contrast grayscale image (values ~100-140)."""
    rng = np.random.default_rng(seed)
    ramp = np.linspace(100.0, 140.0, width)[None, :].repeat(height, axis=0)
    yy, xx = np.mgrid[0:height, 0:width]
    square = (xx >= 10) & (xx < 25) & (yy >= 10) & (yy < 25)
    disc = (xx - 58) ** 2 + (yy - 42) ** 2 <= 10 ** 2
    image = ramp.copy()
    image[square] = 105.0
    image[disc] = 135.0
    image = image + rng.normal(0.0, 1.5, size=image.shape)
    return np.clip(image, 0, 255)


def _stats(name, image):
    print(f"{name}: min={image.min():.1f} max={image.max():.1f} "
          f"mean={image.mean():.1f} std={image.std():.1f}")
    return image


def main():
    image = make_test_image()
    _stats("input (low contrast)", image)
    _stats("log transform       ", log_transform(image))
    _stats("gamma 0.5 (brighter)", gamma_transform(image, 0.5))
    _stats("gamma 2.0 (darker)  ", gamma_transform(image, 2.0))
    stretched = contrast_stretch(image, r1=100.0, r2=140.0, s1=0.0, s2=255.0)
    _stats("contrast stretch    ", stretched)
    plane7 = bit_plane(image, 7)
    plane0 = bit_plane(image, 0)
    print(f"bit plane 7 set pixels: {int((plane7 > 0).sum())} "
          f"(values >= 128)")
    print(f"bit plane 0 set pixels: {int((plane0 > 0).sum())} "
          f"(odd-valued pixels)")
    print("Log and gamma reshape the histogram; the contrast stretch "
          "spreads the narrow 100-140 band across the full 0-255 range.")
    return {
        "input": image,
        "log": log_transform(image),
        "gamma_low": gamma_transform(image, 0.5),
        "gamma_high": gamma_transform(image, 2.0),
        "stretched": stretched,
        "plane7": plane7,
    }


if __name__ == "__main__":
    main()
