"""Perona-Malik anisotropic diffusion denoising (numpy only).

Anisotropic diffusion smooths an image while preserving edges: at each
iteration the image is updated by a weighted average of its neighbours,
where the weight (the edge-stopping function) is close to 1 in flat
regions and close to 0 across strong edges.  Two edge-stopping
functions are supported:

* ``"exponential"``: ``g = exp(-(grad / K)^2)``
* ``"quadratic"``:   ``g = 1 / (1 + (grad / K)^2)``

``K`` (conductance) sets the gradient magnitude treated as an edge.
The explicit update is stable for ``delta_t <= 0.25`` on a 4-neighbour
grid, which is enforced here.
"""

import numpy as np


def _validate_image(image):
    """Return the image as a float64 array, raising ValueError on bad input."""
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a numpy array")
    if image.ndim not in (2, 3):
        raise ValueError(
            f"image must be 2D (grayscale) or 3D (RGB), got {image.ndim}D"
        )
    if image.size == 0:
        raise ValueError("image must not be empty")
    if image.ndim == 3 and image.shape[2] != 3:
        raise ValueError(
            f"RGB image must have 3 channels, got {image.shape[2]}"
        )
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("image must have a numeric dtype")
    arr = image.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def edge_stopping_function(gradient, conductance, mode="exponential"):
    """Edge-stopping weight ``g`` for a gradient magnitude array.

    Returns values in (0, 1]: near 1 for ``|grad| << K`` (diffuse) and
    near 0 for ``|grad| >> K`` (stop at edges).
    """
    if conductance <= 0:
        raise ValueError(f"conductance must be positive, got {conductance}")
    if mode not in ("exponential", "quadratic"):
        raise ValueError(
            f"unknown mode {mode!r}; choose 'exponential' or 'quadratic'"
        )
    ratio = np.asarray(gradient, dtype=np.float64) / conductance
    if mode == "exponential":
        return np.exp(-(ratio ** 2))
    return 1.0 / (1.0 + ratio ** 2)


def _diffuse_2d(image, iterations, conductance, delta_t, mode):
    """One-channel Perona-Malik diffusion with an explicit scheme."""
    current = image.copy()
    for _ in range(iterations):
        padded = np.pad(current, 1, mode="edge")
        north = padded[:-2, 1:-1] - current
        south = padded[2:, 1:-1] - current
        west = padded[1:-1, :-2] - current
        east = padded[1:-1, 2:] - current
        update = (
            edge_stopping_function(north, conductance, mode) * north
            + edge_stopping_function(south, conductance, mode) * south
            + edge_stopping_function(west, conductance, mode) * west
            + edge_stopping_function(east, conductance, mode) * east
        )
        current = current + delta_t * update
    return current


def anisotropic_diffusion(
    image, iterations=20, conductance=30.0, delta_t=0.15, mode="exponential"
):
    """Denoise an image with Perona-Malik anisotropic diffusion.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale or 3D RGB image.
    iterations : int
        Number of diffusion steps; more steps smooth more.
    conductance : float
        Edge threshold ``K``; gradients well above ``K`` are preserved.
    delta_t : float
        Time step; must be in (0, 0.25] for stability of the explicit
        4-neighbour scheme.
    mode : str
        ``"exponential"`` or ``"quadratic"`` edge-stopping function.
    """
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError(f"iterations must be a positive integer, got {iterations!r}")
    if conductance <= 0 or not np.isfinite(conductance):
        raise ValueError(f"conductance must be a positive number, got {conductance}")
    if not (0.0 < delta_t <= 0.25):
        raise ValueError(
            f"delta_t must be in (0, 0.25] for stability, got {delta_t}"
        )
    if mode not in ("exponential", "quadratic"):
        raise ValueError(
            f"unknown mode {mode!r}; choose 'exponential' or 'quadratic'"
        )
    arr = _validate_image(image)
    if arr.ndim == 2:
        return _diffuse_2d(arr, iterations, conductance, delta_t, mode)
    return np.stack(
        [
            _diffuse_2d(arr[:, :, c], iterations, conductance, delta_t, mode)
            for c in range(3)
        ],
        axis=2,
    )


def psnr(reference, other, max_value=255.0):
    """Peak signal-to-noise ratio in dB between two same-shaped images."""
    ref = _validate_image(reference)
    oth = _validate_image(other)
    if ref.shape != oth.shape:
        raise ValueError(
            f"images must have the same shape, got {ref.shape} and {oth.shape}"
        )
    if max_value <= 0:
        raise ValueError(f"max_value must be positive, got {max_value}")
    mse = float(np.mean((ref - oth) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * np.log10(max_value ** 2 / mse)
