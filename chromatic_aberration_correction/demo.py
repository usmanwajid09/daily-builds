"""Demo: lateral chromatic aberration correction on a synthetic image.

Builds a 96x128 RGB image with bright shapes on a dark background,
applies a known aberration (red magnified by 1.015, blue shrunk by
0.985), then estimates the correction scales from the image itself
and resamples the channels back into alignment.  Prints the true vs
estimated scales and the mean absolute red-green channel difference
before vs after correction.
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from chromatic_aberration_correction import (
    apply_chromatic_aberration,
    correct_chromatic_aberration,
)


def make_test_image(height=96, width=128):
    """Bright shapes with soft (anti-aliased) edges on a dark background.

    Edges ramp over ~4 px so that bilinear resampling reproduces them
    well: the misalignment signal then dominates over interpolation
    blur, and correction visibly reduces the red-green difference.
    """
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
    feather = 2.0

    def soft_inside(distance):
        """1 well inside, 0 well outside, smooth ramp across the edge."""
        return np.clip(0.5 + distance / (2.0 * feather), 0.0, 1.0)

    # Bright rectangle.
    rect = np.minimum(
        np.minimum(rows - 24, 71 - rows), np.minimum(cols - 20, 55 - cols)
    )
    # Bright circle.
    circle = 18.0 - np.hypot(rows - 48, cols - 96)
    # Diagonal bright bar.
    bar = 3.0 - np.abs((rows - cols) - 20)
    # Small bright square near a corner (far from centre: strong shift).
    square = np.minimum(
        np.minimum(rows - 8, 19 - rows), np.minimum(cols - 104, 117 - cols)
    )
    mask = np.maximum.reduce(
        [soft_inside(rect), soft_inside(circle),
         soft_inside(bar), soft_inside(square)]
    )
    image = np.full((height, width, 3), 20, dtype=np.float64)
    image += (235.0 * mask)[..., None]
    return np.clip(image, 0, 255).astype(np.uint8)


def mean_abs_channel_diff(image, channel=0):
    """Mean absolute difference between ``channel`` and green."""
    img = image.astype(np.float64)
    return float(np.mean(np.abs(img[:, :, channel] - img[:, :, 1])))


def main():
    image = make_test_image()
    red_scale, blue_scale = 1.015, 0.985

    aberrated = apply_chromatic_aberration(image, red_scale, blue_scale)
    corrected, scales = correct_chromatic_aberration(aberrated)

    print("image shape:", image.shape, "dtype:", image.dtype)
    print(f"true red scale applied:      {red_scale:.3f}")
    print(f"estimated red scale:         {scales['red']:.4f} "
          f"(expected 1/1.015 = {1 / red_scale:.4f})")
    print(f"true blue scale applied:     {blue_scale:.3f}")
    print(f"estimated blue scale:        {scales['blue']:.4f} "
          f"(expected 1/0.985 = {1 / blue_scale:.4f})")
    before = mean_abs_channel_diff(aberrated, channel=0)
    after = mean_abs_channel_diff(corrected, channel=0)
    print(f"mean |red - green| before:   {before:.2f}")
    print(f"mean |red - green| after:    {after:.2f}")
    print(f"reduction factor:            {before / max(after, 1e-9):.1f}x")
    print(f"mean |blue - green| before:  "
          f"{mean_abs_channel_diff(aberrated, channel=2):.2f}")
    print(f"mean |blue - green| after:   "
          f"{mean_abs_channel_diff(corrected, channel=2):.2f}")


if __name__ == "__main__":
    main()
