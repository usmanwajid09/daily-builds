"""Iterative Closest Point (ICP) point-cloud registration from scratch.

Only numpy + stdlib. No scipy, no OpenCV, no matplotlib.

The pipeline:
  1. Find nearest-neighbour correspondences between the (transformed)
     source cloud and the target cloud.
  2. Solve for the best rigid transform (rotation + translation) that
     aligns the matched pairs with the Kabsch algorithm (SVD).
  3. Apply it, and repeat until the RMS error stops improving.

Public API (all in :mod:`icp_registration.icp`):

* :func:`nearest_neighbours` — index of the nearest target point per source point
* :func:`best_rigid_transform` — Kabsch/SVD rigid transform between matched pairs
* :func:`apply_transform` — apply ``R`` and ``t`` to a point cloud
* :func:`rms_error` — root mean square distance between matched pairs
* :func:`icp` — the full iterative registration loop
* :func:`synthetic_clouds` — random clouds with a known ground-truth transform
"""

from icp_registration.icp import (
    apply_transform,
    best_rigid_transform,
    icp,
    nearest_neighbours,
    rms_error,
    synthetic_clouds,
)

__all__ = [
    "apply_transform",
    "best_rigid_transform",
    "icp",
    "nearest_neighbours",
    "rms_error",
    "synthetic_clouds",
]
