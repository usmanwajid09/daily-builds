"""Photometric stereo from scratch (numpy only).

Given N grayscale images of the same Lambertian scene taken under N
different (known) light directions, recover the surface normal and
albedo at every pixel.

Model (per pixel):  I_i = albedo * max(0, n . l_i)
With the (unclamped) linear form I = L @ g, where g = albedo * n,
the unknown g is found by least squares and split into
albedo = |g| and n = g / |g|.
"""

import numpy as np

__all__ = [
    "photometric_stereo",
    "synthetic_sphere_images",
    "mean_angular_error",
    "render_normal_map",
]

_DEFAULT_LIGHTS = np.array(
    [
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [-1.0, 0.0, 1.0],
        [0.0, -1.0, 1.0],
    ],
    dtype=float,
)


def _validate_inputs(images, light_dirs):
    """Validate inputs and return (stacked images (N, H, W), L (N, 3))."""
    images_arr = np.asarray(images, dtype=float)
    if images_arr.ndim != 3:
        raise ValueError(
            f"images must be a list/array of N grayscale images with shape "
            f"(N, H, W); got shape {images_arr.shape}"
        )
    n = images_arr.shape[0]
    if n < 3:
        raise ValueError(
            f"photometric stereo needs at least 3 images, got {n}"
        )
    if images_arr.shape[1] == 0 or images_arr.shape[2] == 0:
        raise ValueError("images must have non-zero height and width")

    light_dirs = np.asarray(light_dirs, dtype=float)
    if light_dirs.ndim != 2 or light_dirs.shape[1] != 3:
        raise ValueError(
            "light_dirs must have shape (N, 3), one 3-D direction per image; "
            f"got shape {light_dirs.shape}"
        )
    if light_dirs.shape[0] != n:
        raise ValueError(
            f"light_dirs must have one row per image: {light_dirs.shape[0]} "
            f"rows for {n} images"
        )
    norms = np.linalg.norm(light_dirs, axis=1)
    if np.any(norms == 0):
        raise ValueError(
            "light_dirs must not contain a zero vector; every light "
            "direction must be non-zero"
        )
    return images_arr, light_dirs / norms[:, None]


def photometric_stereo(images, light_dirs):
    """Recover per-pixel normals and albedo from N images under N lights.

    Parameters
    ----------
    images : list/array of N grayscale images, each (H, W).
    light_dirs : (N, 3) array of light direction vectors (need not be
        unit length; they are normalised internally).

    Returns
    -------
    normals : (H, W, 3) float array of unit surface normals.
    albedo : (H, W) float array of albedos (same scale as the images).

    Notes
    -----
    Solves, per pixel, the least-squares problem I = L @ g with
    g = albedo * n, then sets albedo = |g| and n = g / |g|. A light
    contributes to a pixel's solve only if that pixel is actually lit
    by it (intensity above a tiny threshold): a shadowed light's
    intensity is clamped to 0 by the Lambertian max(0, n . l), so
    including it would bias the solve. Pixels lit by fewer than 3
    lights, or whose recovered |g| is (near) zero, get albedo 0 and
    the fallback normal (0, 0, 1), so no NaNs appear for black /
    shadowed pixels.
    """
    images_arr, lights = _validate_inputs(images, light_dirs)
    n, h, w = images_arr.shape

    # I: (H*W, N) pixel intensities.
    pixels = images_arr.reshape(n, h * w).T  # (H*W, N)
    scale = float(np.max(pixels)) if pixels.size else 0.0
    active = pixels > 1e-9 * max(scale, 1.0)  # (H*W, N) lit lights

    g = np.zeros((h * w, 3))
    # Group pixels by which lights are active (2**N patterns); solve
    # each group with the pseudo-inverse of its light subset.
    patterns = np.packbits(active, axis=1)
    for pattern in np.unique(patterns, axis=0):
        rows = np.all(patterns == pattern, axis=1)
        light_idx = np.flatnonzero(
            np.unpackbits(pattern, count=n).astype(bool)
        )
        if light_idx.size < 3:
            continue  # too few lit lights: keep the fallback normal
        pinv = np.linalg.pinv(lights[light_idx])  # (3, |S|)
        g[rows] = pixels[np.ix_(rows, light_idx)] @ pinv.T

    albedo_flat = np.linalg.norm(g, axis=1)  # (H*W,)
    normals_flat = np.zeros_like(g)
    nonzero = albedo_flat > 1e-12
    normals_flat[nonzero] = g[nonzero] / albedo_flat[nonzero, None]
    # Fallback for near-zero intensity / under-lit pixels.
    normals_flat[~nonzero] = np.array([0.0, 0.0, 1.0])

    normals = normals_flat.reshape(h, w, 3)
    albedo = albedo_flat.reshape(h, w)
    return normals, albedo


def synthetic_sphere_images(size=64, light_dirs=None, albedo_value=0.8):
    """Render a Lambertian sphere under the given lights.

    Parameters
    ----------
    size : int, image height/width (square).
    light_dirs : (N, 3) array of light directions; defaults to 5 lights
        (one frontal, four tilted).
    albedo_value : float, constant albedo of the sphere surface.

    Returns
    -------
    images : (N, size, size) float array, intensities in [0, albedo_value].
    true_normals : (size, size, 3) float array of true unit normals
        (background pixels get (0, 0, 1)).
    true_albedo : (size, size) float array (albedo_value on the sphere,
        0 outside).
    """
    if light_dirs is None:
        light_dirs = _DEFAULT_LIGHTS.copy()
    light_dirs = np.asarray(light_dirs, dtype=float)
    if light_dirs.ndim != 2 or light_dirs.shape[1] != 3:
        raise ValueError(
            "light_dirs must have shape (N, 3); "
            f"got shape {light_dirs.shape}"
        )
    norms = np.linalg.norm(light_dirs, axis=1)
    if np.any(norms == 0):
        raise ValueError("light_dirs must not contain a zero vector")
    lights = light_dirs / norms[:, None]

    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = (size - 1) / 2.0
    radius = size / 2.0 - 1.0
    dx = (xx - cx) / radius
    dy = (yy - cy) / radius
    r2 = dx ** 2 + dy ** 2
    mask = r2 <= 1.0
    dz = np.zeros_like(dx)
    dz[mask] = np.sqrt(1.0 - r2[mask])

    true_normals = np.zeros((size, size, 3))
    true_normals[..., 0] = dx
    true_normals[..., 1] = dy
    true_normals[..., 2] = dz
    true_normals[~mask] = np.array([0.0, 0.0, 1.0])

    true_albedo = np.where(mask, float(albedo_value), 0.0)

    # Lambertian shading: I = albedo * max(0, n . l)
    dots = np.einsum("hwc,nc->nhw", true_normals, lights)
    images = true_albedo[None, :, :] * np.clip(dots, 0.0, None)
    return images, true_normals, true_albedo


def mean_angular_error(normals, true_normals, mask=None):
    """Mean angle (degrees) between estimated and true normals.

    Parameters
    ----------
    normals, true_normals : (H, W, 3) arrays of (unit) normals.
    mask : optional (H, W) boolean array; only masked pixels count.

    Returns
    -------
    float, mean angular error in degrees over the selected pixels.
    """
    normals = np.asarray(normals, dtype=float)
    true_normals = np.asarray(true_normals, dtype=float)
    if normals.shape != true_normals.shape:
        raise ValueError(
            f"normals and true_normals must have the same shape; got "
            f"{normals.shape} and {true_normals.shape}"
        )
    if mask is None:
        mask = np.ones(normals.shape[:2], dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        raise ValueError("mask selects no pixels")

    dots = np.einsum("hwc,hwc->hw", normals, true_normals)[mask]
    dots = np.clip(dots, -1.0, 1.0)
    angles = np.degrees(np.arccos(dots))
    return float(np.mean(angles))


def render_normal_map(normals):
    """Map normals in [-1, 1] to a uint8 RGB image in [0, 255].

    Convention: R = x, G = y, B = z, so an upward-facing surface
    (0, 0, 1) renders as (127, 127, 255).
    """
    normals = np.asarray(normals, dtype=float)
    if normals.ndim != 3 or normals.shape[2] != 3:
        raise ValueError(
            f"normals must have shape (H, W, 3); got {normals.shape}"
        )
    rgb = np.clip((normals + 1.0) / 2.0 * 255.0, 0, 255)
    return np.round(rgb).astype(np.uint8)
