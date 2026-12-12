"""Poisson image editing: seamless cloning (Perez et al., 2003).

A masked region of a source image is pasted into a target so that the
*gradients* inside the region come from the source while the *values* on the
region boundary match the target.  For each pixel p in the mask this is the
Poisson equation

    4 f_p - sum_{q neighbour of p} f_q  =  4 s_p - sum_q s_q

where s is the source (guidance field = source Laplacian) and neighbours q
outside the mask contribute their known target values.  The linear system is
solved iteratively with Jacobi or red-black Gauss-Seidel sweeps (both fully
vectorised with numpy) until the largest update falls below ``tol``.

Images may be grayscale (HxW) or colour (HxWx3), uint8 or float; the solve
runs per channel in float and the result matches the target's scale.
"""
import numpy as np

_METHODS = ("jacobi", "gauss-seidel")


def _validate_image(image, name):
    img = np.asarray(image)
    if img.ndim not in (2, 3) or (img.ndim == 3 and img.shape[2] != 3):
        raise ValueError(f"{name} must be HxW or HxWx3, got shape {img.shape}")
    if min(img.shape[:2]) < 3:
        raise ValueError(f"{name} must be at least 3x3, got shape {img.shape}")
    if not np.all(np.isfinite(img.astype(float))):
        raise ValueError(f"{name} contains non-finite values")
    return img


def _place(source, mask, target_shape, offset):
    """Place source+mask onto a target-sized canvas at ``offset`` (dy, dx).

    Parts falling outside the target are cropped.  Returns aligned float
    source canvas and boolean mask canvas.
    """
    dy, dx = offset
    if not all(isinstance(v, (int, np.integer)) for v in offset):
        raise ValueError("offset must be a (dy, dx) pair of integers")
    th, tw = target_shape[:2]
    sh, sw = source.shape[:2]
    channels = source.shape[2:]  # () or (3,)
    canvas = np.zeros((th, tw) + channels)
    mask_canvas = np.zeros((th, tw), dtype=bool)
    # Overlap region in target and source coordinates.
    ty0, ty1 = max(dy, 0), min(dy + sh, th)
    tx0, tx1 = max(dx, 0), min(dx + sw, tw)
    if ty1 <= ty0 or tx1 <= tx0:
        raise ValueError("offset places the source entirely outside the target")
    sy0, sx0 = ty0 - dy, tx0 - dx
    canvas[ty0:ty1, tx0:tx1] = source[sy0:sy0 + (ty1 - ty0),
                                       sx0:sx0 + (tx1 - tx0)]
    mask_canvas[ty0:ty1, tx0:tx1] = mask[sy0:sy0 + (ty1 - ty0),
                                          sx0:sx0 + (tx1 - tx0)]
    return canvas, mask_canvas


def _neighbour_sum(img):
    """Sum of 4-neighbours; image borders replicate the edge pixel."""
    padded = np.pad(img, ((1, 1), (1, 1)) + ((0, 0),) * (img.ndim - 2),
                    mode="edge")
    return (padded[:-2, 1:-1] + padded[2:, 1:-1]
            + padded[1:-1, :-2] + padded[1:-1, 2:])


def poisson_solve(source, target, mask, max_iterations=2000, tol=1e-4,
                  method="gauss-seidel"):
    """Solve the Poisson system for same-size source/target/mask.

    Returns (result float array, iterations used, final max update).
    Pixels outside the mask equal the target exactly.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if tol <= 0:
        raise ValueError("tol must be positive")
    src = np.asarray(source, dtype=float)
    tgt = np.asarray(target, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if src.shape != tgt.shape or mask.shape != src.shape[:2]:
        raise ValueError(f"shape mismatch: source {src.shape}, "
                         f"target {tgt.shape}, mask {mask.shape}")
    if not mask.any():
        return tgt.copy(), 0, 0.0
    single = src.ndim == 2
    if single:
        src, tgt = src[..., None], tgt[..., None]
    guidance = 4.0 * src - _neighbour_sum(src)  # source Laplacian term
    mask3 = np.broadcast_to(mask[..., None], src.shape)
    # Initial guess: target values (already correct on the boundary).
    f = tgt.copy()
    # Red/black checkerboard for Gauss-Seidel.
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    red = ((yy + xx) % 2 == 0)[..., None]
    change = np.inf
    for iteration in range(1, max_iterations + 1):
        if method == "jacobi":
            updated = (_neighbour_sum(f) + guidance) / 4.0
            new_f = np.where(mask3, updated, f)
            change = float(np.abs(new_f - f)[mask3].max())
            f = new_f
        else:
            change = 0.0
            for colour in (red, ~red):
                updated = (_neighbour_sum(f) + guidance) / 4.0
                active = mask3 & colour
                if active.any():
                    change = max(change,
                                 float(np.abs(updated - f)[active].max()))
                f = np.where(active, updated, f)
        if change < tol:
            break
    result = f[..., 0] if single else f
    return result, iteration, change


def seamless_clone(source, target, mask, offset=(0, 0), max_iterations=2000,
                   tol=1e-4, method="gauss-seidel", return_info=False):
    """Paste the masked part of ``source`` into ``target`` seamlessly.

    ``mask`` is a boolean array matching the source's HxW; ``offset`` (dy, dx)
    positions the source's top-left corner on the target (cropping overflow).
    With ``return_info=True`` also returns a dict with iterations, final max
    update and masked pixel count.
    """
    source = _validate_image(source, "source")
    target = _validate_image(target, "target")
    mask = np.asarray(mask)
    if mask.shape != source.shape[:2]:
        raise ValueError(f"mask shape {mask.shape} must match source "
                         f"HxW {source.shape[:2]}")
    if mask.dtype != bool:
        mask = mask.astype(bool)
    if (source.ndim == 3) != (target.ndim == 3):
        raise ValueError("source and target must both be grayscale or both colour")
    aligned_src, aligned_mask = _place(source.astype(float), mask,
                                       target.shape, offset)
    if not aligned_mask.any():
        raise ValueError("mask selects no pixels inside the target")
    result, iterations, change = poisson_solve(
        aligned_src, target.astype(float), aligned_mask,
        max_iterations=max_iterations, tol=tol, method=method)
    if target.dtype == np.uint8:
        result = np.clip(np.round(result), 0, 255).astype(np.uint8)
    if return_info:
        info = {"iterations": iterations, "final_change": change,
                "masked_pixels": int(aligned_mask.sum())}
        return result, info
    return result
