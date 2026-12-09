"""Demo: census-transform stereo disparity on a synthetic shifted pair."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from census_transform.census import census_transform, compute_disparity

TRUE_DISPARITY = 6


def make_stereo_pair(height=60, width=90, seed=3):
    """Random texture; right image is the left shifted by TRUE_DISPARITY.

    A brightness gain/offset is applied to the right image to show the
    census transform's invariance to monotonic brightness changes.
    """
    rng = np.random.default_rng(seed)
    base = rng.random((height, width + TRUE_DISPARITY))
    left = base[:, :width]
    # Same point appears TRUE_DISPARITY columns further left here.
    right = 0.7 * base[:, TRUE_DISPARITY:] + 0.2  # gain + offset
    return left, right


def main():
    left, right = make_stereo_pair()
    codes = census_transform(left, window=(5, 5))
    disparity = compute_disparity(left, right, max_disparity=12, window=(5, 5))
    interior = disparity[5:-5, 15:-5]
    correct = float(np.mean(interior == TRUE_DISPARITY))
    print(f"images: {left.shape[0]}x{left.shape[1]} grayscale stereo pair")
    print(f"census codes: shape={codes.shape}, dtype={codes.dtype}")
    print(f"true disparity: {TRUE_DISPARITY}")
    print(f"median estimated disparity (interior): {np.median(interior):.0f}")
    print(f"interior pixels exactly correct: {correct:.1%}")
    return disparity


if __name__ == "__main__":
    main()
