"""Osher-Rudin shock filter for edge sharpening (numpy only).

Images are float arrays in ``[0, 1]``: grayscale ``(H, W)`` or RGB
``(H, W, 3)`` (each channel is filtered independently).

The shock filter evolves the image by the PDE

    u_t = -sign(Laplacian(u)) * |grad(u)|

Pixels on the bright side of a blurred edge (negative Laplacian) are
pushed brighter and pixels on the dark side are pushed darker, so a
soft ramp collapses towards a sharp step -- a "shock" -- while flat
regions, where the gradient is zero, do not move at all.  The Laplacian
and gradient are measured on a lightly Gaussian-smoothed copy each
iteration, which keeps noise from creating spurious shocks.
"""

import numpy as np


def _validate_image(image, name="image"):
    """Return ``image`` as a float64 array, or raise ``ValueError``."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"{name} must be 2-D grayscale (H, W) or 3-D RGB (H, W, 3), "
            f"got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            f"{name} with 3 dimensions must have 3 channels, "
            f"got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError(f"{name} must not be empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"{name} values must lie in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}]")
    return arr


def _validate_positive(value, name, upper=None):
    if isinstance(value, bool) or not np.isscalar(value):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    if upper is not None and value > upper:
        raise ValueError(f"{name} must be at most {upper}, got {value}")
    return value


def gaussian_blur(image, sigma=1.0):
    """Separable Gaussian blur of a ``[0, 1]`` image (edge replication)."""
    arr = _validate_image(image)
    sigma = _validate_positive(sigma, "sigma")
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    work = arr[:, :, None] if arr.ndim == 2 else arr
    for axis in (0, 1):
        pad = [(0, 0)] * 3
        pad[axis] = (radius, radius)
        padded = np.pad(work, pad, mode="edge")
        out = np.zeros_like(work)
        for i, weight in enumerate(kernel):
            window = [slice(None)] * 3
            window[axis] = slice(i, i + work.shape[axis])
            out += weight * padded[tuple(window)]
        work = out
    return work[:, :, 0] if arr.ndim == 2 else work


def laplacian(image):
    """4-neighbour Laplacian of a ``[0, 1]`` image (edge replication)."""
    arr = _validate_image(image)
    work = arr[:, :, None] if arr.ndim == 2 else arr
    padded = np.pad(work, ((1, 1), (1, 1), (0, 0)), mode="edge")
    out = (padded[:-2, 1:-1] + padded[2:, 1:-1]
           + padded[1:-1, :-2] + padded[1:-1, 2:]
           - 4.0 * padded[1:-1, 1:-1])
    return out[:, :, 0] if arr.ndim == 2 else out


def gradient_magnitude(image):
    """Per-pixel ``|grad(u)|`` via central differences."""
    arr = _validate_image(image)
    work = arr[:, :, None] if arr.ndim == 2 else arr
    padded = np.pad(work, ((1, 1), (1, 1), (0, 0)), mode="edge")
    dy = 0.5 * (padded[2:, 1:-1] - padded[:-2, 1:-1])
    dx = 0.5 * (padded[1:-1, 2:] - padded[1:-1, :-2])
    out = np.hypot(dx, dy)
    return out[:, :, 0] if arr.ndim == 2 else out


def shock_step(image, dt=0.1, sigma=1.0):
    """One explicit Euler step of the shock PDE, clipped to ``[0, 1]``.

    ``dt`` is the time step (at most 0.5 for stability) and ``sigma``
    the Gaussian smoothing used before measuring the Laplacian and
    gradient.
    """
    arr = _validate_image(image)
    dt = _validate_positive(dt, "dt", upper=0.5)
    sigma = _validate_positive(sigma, "sigma")
    smoothed = gaussian_blur(arr, sigma)
    update = -np.sign(laplacian(smoothed)) * gradient_magnitude(smoothed)
    return np.clip(arr + dt * update, 0.0, 1.0)


def shock_filter(image, iterations=10, dt=0.1, sigma=1.0):
    """Sharpen blurred edges by iterating :func:`shock_step`.

    ``iterations=0`` returns an unchanged copy.  More iterations (or a
    larger ``dt``) produce a steeper, more step-like edge; flat regions
    are untouched.  Returns a new float64 array in ``[0, 1]`` with the
    same shape as the input, which is not modified.
    """
    arr = _validate_image(image)
    if isinstance(iterations, bool) or not isinstance(
            iterations, (int, np.integer)):
        raise ValueError(f"iterations must be an integer, got {iterations!r}")
    if iterations < 0:
        raise ValueError(f"iterations must be at least 0, got {iterations}")
    dt = _validate_positive(dt, "dt", upper=0.5)
    sigma = _validate_positive(sigma, "sigma")
    out = arr.copy()
    for _ in range(int(iterations)):
        out = shock_step(out, dt=dt, sigma=sigma)
    return out


def max_edge_gradient(image):
    """Largest gradient magnitude in the image (edge sharpness proxy)."""
    return float(gradient_magnitude(image).max())
