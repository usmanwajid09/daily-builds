"""Laplacian sharpening (numpy only).

Sharpens an image by subtracting a scaled Laplacian response from the
original: ``sharpened = image - strength * laplacian(image)``.  The
Laplacian kernels used here have a negative centre, so the response is
negative at bright spots and positive at dark spots; subtracting it
boosts local contrast.  Works on grayscale (2D) and RGB (3D) images.
"""

import numpy as np

_KERNELS = {
    "4-neighbour": np.array(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    ),
    "8-neighbour": np.array(
        [[1.0, 1.0, 1.0], [1.0, -8.0, 1.0], [1.0, 1.0, 1.0]],
        dtype=np.float64,
    ),
}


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


def _convolve3x3(image, kernel):
    """Convolve a 2D array with a 3x3 kernel using replicate padding."""
    padded = np.pad(image, 1, mode="edge")
    out = np.zeros_like(image, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * padded[dy : dy + image.shape[0], dx : dx + image.shape[1]]
    return out


def laplacian_response(image, kernel="8-neighbour"):
    """Return the Laplacian response of an image (same shape, float64).

    Parameters
    ----------
    image : np.ndarray
        2D grayscale or 3D RGB image.
    kernel : str
        ``"4-neighbour"`` or ``"8-neighbour"`` Laplacian kernel.
    """
    if kernel not in _KERNELS:
        raise ValueError(
            f"unknown kernel {kernel!r}; choose from {sorted(_KERNELS)}"
        )
    arr = _validate_image(image)
    kern = _KERNELS[kernel]
    if arr.ndim == 2:
        return _convolve3x3(arr, kern)
    return np.stack([_convolve3x3(arr[:, :, c], kern) for c in range(3)], axis=2)


def laplacian_sharpen(image, strength=1.0, kernel="8-neighbour"):
    """Sharpen an image with its Laplacian response.

    ``sharpened = image - strength * laplacian(image)``.  Larger
    ``strength`` gives stronger sharpening but can overshoot and create
    halos.  The result is clipped to the input value range (or [0, 255]
    for images already in that range) and returned as float64.
    """
    if not np.isfinite(strength):
        raise ValueError("strength must be a finite number")
    if strength < 0:
        raise ValueError(f"strength must be >= 0, got {strength}")
    arr = _validate_image(image)
    response = laplacian_response(arr, kernel=kernel)
    sharpened = arr - strength * response
    if arr.min() >= 0.0 and arr.max() <= 255.0:
        return np.clip(sharpened, 0.0, 255.0)
    return np.clip(sharpened, arr.min(), arr.max())


def mean_abs_laplacian(image, kernel="8-neighbour"):
    """Mean absolute Laplacian response — a simple sharpness score."""
    return float(np.mean(np.abs(laplacian_response(image, kernel=kernel))))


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
