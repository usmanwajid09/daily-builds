"""Demo: joint bilateral upsampling of a coarse depth-like map.

The ground truth is a 64x64 step whose edge (column 34) is not aligned
to the 4x downsampling grid, so plain nearest-neighbour upsampling of
the 16x16 low-resolution map puts the edge in the wrong place.  A
high-resolution guide image with the edge in the right place lets
joint bilateral upsampling recover it.  All values are in [0, 1].
"""

import os, sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from joint_upscaling_filter.joint_upscaling_filter import (
    joint_bilateral_upsample,
    mean_squared_error,
    nearest_neighbour_upsample,
)

FACTOR = 4
EDGE = 34


def make_demo_data():
    """Return (low_res, guide, ground_truth) for the step-edge demo."""
    truth = np.full((64, 64), 0.2)
    truth[:, EDGE:] = 0.8
    low_res = truth.reshape(16, FACTOR, 16, FACTOR).mean(axis=(1, 3))
    guide = np.full((64, 64), 0.3)
    guide[:, EDGE:] = 0.7
    return low_res, guide, truth


def main():
    low_res, guide, truth = make_demo_data()
    upsampled = joint_bilateral_upsample(low_res, guide, FACTOR,
                                         sigma_range=0.05)
    nearest = nearest_neighbour_upsample(low_res, FACTOR)
    print(f"low-res {low_res.shape} -> upsampled {upsampled.shape} "
          f"(factor {FACTOR})")
    print(f"MSE vs ground truth, nearest-neighbour: "
          f"{mean_squared_error(nearest, truth):.6f}")
    print(f"MSE vs ground truth, joint bilateral:   "
          f"{mean_squared_error(upsampled, truth):.6f}")
    row = upsampled[32, EDGE - 3:EDGE + 3]
    print("centre-row profile across edge:",
          " ".join(f"{value:.3f}" for value in row))
    return upsampled


if __name__ == "__main__":
    main()
