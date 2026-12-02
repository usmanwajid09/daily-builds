"""Demo: Farneback-style dense optical flow on a synthetic pair.

Builds a 48x64 image (bright disc + bright rectangle), shifts it by
(dx, dy) = (3, 2) pixels, estimates the dense flow with polynomial
expansion, and prints the mean estimated displacement inside the disc,
the mean absolute error against the true shift, and the fraction of
disc pixels whose error is under 1 pixel.  Also checks the zero-motion
case (identical frames) as a sanity check.
"""

import os
import sys

import numpy as np

# Allow running as `python farneback_flow/demo.py` from any cwd.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from farneback_flow.farneback_flow import (
    farneback_flow,
    flow_magnitude,
    mean_flow_in_mask,
)


def make_test_image(height=48, width=64):
    """Textured scene: bright disc + rectangle on a dark background,
    with a sinusoidal texture added over the whole image.

    The texture makes the flow well defined everywhere (a flat disc
    interior carries no motion signal on its own).
    """
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width), dtype=np.float64)
    image[(yy - 18) ** 2 + (xx - 20) ** 2 <= 9 ** 2] = 200.0
    image[32:42, 42:56] = 180.0
    image = image + 30.0 * np.sin(0.30 * xx) * np.cos(0.25 * yy)
    return image


def shift_image(image, dx, dy):
    """Shift an image by integer pixels, filling vacated pixels with 0."""
    height, width = image.shape
    out = np.zeros_like(image)
    y_src = slice(max(0, -dy), height - max(0, dy))
    y_dst = slice(max(0, dy), height - max(0, -dy))
    x_src = slice(max(0, -dx), width - max(0, dx))
    x_dst = slice(max(0, dx), width - max(0, -dx))
    out[y_dst, x_dst] = image[y_src, x_src]
    return out


def main():
    img1 = make_test_image()
    true_dx, true_dy = 3, 2
    img2 = shift_image(img1, true_dx, true_dy)
    flow = farneback_flow(img1, img2, window=5, pyramid_levels=2, iterations=2)
    # Evaluate over the interior (borders lose signal to the shift).
    interior = np.zeros(img1.shape, dtype=bool)
    interior[6:-6, 6:-6] = True
    mean_flow = mean_flow_in_mask(flow, interior)
    error = np.abs(flow[interior] - np.array([true_dx, true_dy])).mean()
    err_mag = np.sqrt(((flow[interior] - np.array([true_dx, true_dy])) ** 2).sum(axis=1))
    within_1px = float(np.mean(err_mag < 1.0))
    print(f"Image size: {img1.shape[0]}x{img1.shape[1]}, true shift: ({true_dx}, {true_dy})")
    print(f"Mean flow (interior): ({mean_flow[0]:.2f}, {mean_flow[1]:.2f})")
    print(f"Mean absolute error (interior): {error:.3f} px")
    print(f"Interior pixels with error < 1 px: {within_1px * 100:.1f}%")
    zero_flow = farneback_flow(img1, img1, window=5, pyramid_levels=2, iterations=2)
    print(f"Zero-motion max flow magnitude: {flow_magnitude(zero_flow).max():.4f} px")


if __name__ == "__main__":
    main()
