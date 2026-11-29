"""Block-matching optical flow.

Motion between two grayscale frames is estimated block by block: for
each non-overlapping ``block_size`` x ``block_size`` block of the first
frame, an exhaustive search over a square window of radius
``search_radius`` in the second frame finds the displacement with the
lowest sum of absolute differences (SAD).  Blocks whose best SAD is
still large (mean absolute difference above ``max_mean_abs_diff``) are
marked occluded -- something appeared, disappeared, or moved too far
-- and get a zero flow vector instead of an unreliable one.

Only NumPy and the standard library are used.
"""

import numpy as np


def _validate_frame(frame, name):
    arr = np.asarray(frame, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_params(block_size, search_radius, max_mean_abs_diff):
    if not isinstance(block_size, (int, np.integer)) or block_size < 1:
        raise ValueError(f"block_size must be a positive integer, got {block_size}")
    if not isinstance(search_radius, (int, np.integer)) or search_radius < 0:
        raise ValueError(
            f"search_radius must be a non-negative integer, got {search_radius}"
        )
    if max_mean_abs_diff < 0:
        raise ValueError(
            f"max_mean_abs_diff must be >= 0, got {max_mean_abs_diff}"
        )


def block_matching_flow(frame1, frame2, block_size=8, search_radius=7,
                        max_mean_abs_diff=40.0):
    """Estimate dense-ish optical flow between two frames.

    Parameters
    ----------
    frame1, frame2 : 2D array-like
        Grayscale frames of identical shape.
    block_size : int
        Side length of each square block.
    search_radius : int
        Maximum displacement (in pixels) searched in each direction.
    max_mean_abs_diff : float
        A block is flagged occluded when its best match still differs
        by more than this mean absolute difference per pixel.

    Returns
    -------
    flow_y, flow_x : int ndarrays, shape (n_block_rows, n_block_cols)
        Vertical / horizontal displacement per block (positive ``flow_x``
        means the content moved right, positive ``flow_y`` down).
    mean_abs_diff : float ndarray, same shape
        Best-match mean absolute difference per block.
    occluded : bool ndarray, same shape
        True where the block is occluded (best match too poor).
    """
    _validate_params(block_size, search_radius, max_mean_abs_diff)
    img1 = _validate_frame(frame1, "frame1")
    img2 = _validate_frame(frame2, "frame2")
    if img1.shape != img2.shape:
        raise ValueError(
            f"frame1 shape {img1.shape} != frame2 shape {img2.shape}"
        )
    rows, cols = img1.shape
    n_block_rows = rows // block_size
    n_block_cols = cols // block_size
    if n_block_rows == 0 or n_block_cols == 0:
        raise ValueError(
            f"block_size {block_size} is larger than frame shape {img1.shape}"
        )
    flow_y = np.zeros((n_block_rows, n_block_cols), dtype=np.int64)
    flow_x = np.zeros((n_block_rows, n_block_cols), dtype=np.int64)
    mean_abs_diff = np.zeros((n_block_rows, n_block_cols), dtype=np.float64)
    occluded = np.zeros((n_block_rows, n_block_cols), dtype=bool)
    for br in range(n_block_rows):
        for bc in range(n_block_cols):
            r0, c0 = br * block_size, bc * block_size
            block = img1[r0 : r0 + block_size, c0 : c0 + block_size]
            best_sad = np.inf
            best_dy = best_dx = 0
            for dy in range(-search_radius, search_radius + 1):
                for dx in range(-search_radius, search_radius + 1):
                    r1, c1 = r0 + dy, c0 + dx
                    if (
                        r1 < 0
                        or c1 < 0
                        or r1 + block_size > rows
                        or c1 + block_size > cols
                    ):
                        continue
                    candidate = img2[r1 : r1 + block_size, c1 : c1 + block_size]
                    sad = float(np.sum(np.abs(block - candidate)))
                    if sad < best_sad:
                        best_sad, best_dy, best_dx = sad, dy, dx
            mad = best_sad / (block_size * block_size)
            mean_abs_diff[br, bc] = mad
            if mad > max_mean_abs_diff:
                occluded[br, bc] = True
            else:
                flow_y[br, bc] = best_dy
                flow_x[br, bc] = best_dx
    return flow_y, flow_x, mean_abs_diff, occluded


def mean_flow(flow_y, flow_x, occluded=None):
    """Mean (dy, dx) over non-occluded blocks, as a ``(dy, dx)`` tuple."""
    fy = np.asarray(flow_y, dtype=np.float64)
    fx = np.asarray(flow_x, dtype=np.float64)
    if occluded is not None:
        mask = ~np.asarray(occluded, dtype=bool)
        if not np.any(mask):
            raise ValueError("all blocks are occluded; no flow to average")
        fy, fx = fy[mask], fx[mask]
    return float(np.mean(fy)), float(np.mean(fx))
