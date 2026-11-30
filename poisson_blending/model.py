"""Poisson (gradient-domain) seamless cloning, numpy only.

Solves the Poisson equation over a masked patch: the blended patch
keeps the *gradients* of the source patch while matching the target
image on the patch boundary.  That removes the visible seam a naive
paste leaves.  The linear system is small (one unknown per masked
pixel) and is solved directly with ``numpy.linalg.solve``.

For a patch pixel p inside the mask, with source values s and blended
values u:

    4*u[p] - sum(u[q] for neighbours q inside the mask)
        = 4*s[p] - sum(s[q] for all neighbours q)
          + sum(target[q] for neighbours q outside the mask)

Neighbours outside the source patch use edge-replicated source values
for the gradient and target values for the boundary condition.
"""

import numpy as np

__all__ = ["poisson_blend", "naive_paste", "seam_error"]


def _as_float_image(image, name):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {image.shape}")
    if image.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(image).all():
        raise ValueError(f"{name} must contain only finite values")
    return image


def _validate_placement(target, source, top_left):
    if len(top_left) != 2:
        raise ValueError(f"top_left must be (row, col), got {top_left!r}")
    row, col = (int(v) for v in top_left)
    if row < 0 or col < 0:
        raise ValueError(f"top_left {top_left} must not be negative")
    if row + source.shape[0] > target.shape[0]:
        raise ValueError(
            f"source patch of height {source.shape[0]} placed at row {row} "
            f"overflows target of height {target.shape[0]}"
        )
    if col + source.shape[1] > target.shape[1]:
        raise ValueError(
            f"source patch of width {source.shape[1]} placed at col {col} "
            f"overflows target of width {target.shape[1]}"
        )
    return row, col


def _validate_mask(mask, source):
    if mask is None:
        return np.ones(source.shape, dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != source.shape:
        raise ValueError(
            f"mask shape {mask.shape} does not match source shape "
            f"{source.shape}"
        )
    return mask


def poisson_blend(target, source, top_left, mask=None):
    """Blend ``source`` into ``target`` at ``top_left`` (row, col).

    Only pixels where ``mask`` is True (default: the whole patch) are
    solved for; the rest of the target is untouched.  Returns a new
    image; neither input is modified.
    """
    target = _as_float_image(target, "target")
    source = _as_float_image(source, "source")
    row, col = _validate_placement(target, source, top_left)
    mask = _validate_mask(mask, source)
    if not mask.any():
        return target.copy()

    padded_source = np.pad(source, 1, mode="edge")
    index = -np.ones(source.shape, dtype=int)
    index[mask] = np.arange(int(mask.sum()))
    n = int(mask.sum())
    matrix = np.zeros((n, n))
    rhs = np.zeros(n)
    rows, cols = np.nonzero(mask)
    for k, (i, j) in enumerate(zip(rows, cols)):
        matrix[k, k] = 4.0
        # Divergence of the source gradient at (i, j).
        rhs[k] = (
            4.0 * padded_source[i + 1, j + 1]
            - padded_source[i, j + 1]
            - padded_source[i + 2, j + 1]
            - padded_source[i + 1, j]
            - padded_source[i + 1, j + 2]
        )
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < source.shape[0] and 0 <= nj < source.shape[1] \
                    and mask[ni, nj]:
                matrix[k, index[ni, nj]] = -1.0
            else:
                # Boundary condition: the target value just outside
                # the mask (or just outside the patch).
                rhs[k] += target[row + ni, col + nj]
    solution = np.linalg.solve(matrix, rhs)
    blended = target.copy()
    blended[row:row + source.shape[0], col:col + source.shape[1]][mask] = \
        solution
    return blended


def naive_paste(target, source, top_left, mask=None):
    """Paste ``source`` into ``target`` at ``top_left`` with no blending."""
    target = _as_float_image(target, "target")
    source = _as_float_image(source, "source")
    row, col = _validate_placement(target, source, top_left)
    mask = _validate_mask(mask, source)
    pasted = target.copy()
    region = pasted[row:row + source.shape[0], col:col + source.shape[1]]
    region[mask] = source[mask]
    return pasted


def seam_error(blended, target, top_left, mask):
    """Mean absolute jump across the mask boundary.

    For every masked pixel adjacent to an unmasked pixel, compares the
    blended value with the target value just outside the mask.  A
    seamless blend has a small value; a naive paste has a large one.
    """
    blended = _as_float_image(blended, "blended")
    target = _as_float_image(target, "target")
    if blended.shape != target.shape:
        raise ValueError(
            f"blended shape {blended.shape} does not match target shape "
            f"{target.shape}"
        )
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    row, col = _validate_placement(target, mask, top_left)
    if not mask.any():
        raise ValueError("mask is empty, so there is no boundary to measure")
    errors = []
    rows, cols = np.nonzero(mask)
    for i, j in zip(rows, cols):
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if not (0 <= ni < mask.shape[0] and 0 <= nj < mask.shape[1]
                    and mask[ni, nj]):
                errors.append(abs(blended[row + i, col + j]
                                  - target[row + ni, col + nj]))
    if not errors:
        raise ValueError("mask has no boundary (it covers the whole patch)")
    return float(np.mean(errors))