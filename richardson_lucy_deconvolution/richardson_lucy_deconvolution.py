"""Richardson-Lucy iterative deconvolution (numpy only).

Recovers a sharp image from a blurred one when the point spread
function (PSF) is known, using the multiplicative Richardson-Lucy
update::

    estimate <- estimate * conv(blurred / conv(estimate, PSF), PSF*)

where ``PSF*`` is the flipped PSF.  All convolutions are done with the
FFT, so large PSFs stay fast.  The estimate is kept non-negative, which
is the natural constraint for images.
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


def _validate_psf(psf):
    """Return a normalised, non-negative 2D PSF with odd dimensions."""
    if not isinstance(psf, np.ndarray):
        raise ValueError("psf must be a numpy array")
    if psf.ndim != 2:
        raise ValueError(f"psf must be 2D, got {psf.ndim}D")
    if psf.shape[0] % 2 == 0 or psf.shape[1] % 2 == 0:
        raise ValueError(
            f"psf must have odd dimensions, got {psf.shape}"
        )
    if np.any(psf < 0):
        raise ValueError("psf must not contain negative values")
    total = float(psf.sum())
    if total <= 0:
        raise ValueError("psf must have a positive sum")
    return psf.astype(np.float64) / total


def make_gaussian_psf(size=15, sigma=2.0):
    """Normalised 2D Gaussian PSF with odd ``size`` and ``sigma > 0``."""
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 == 0:
        raise ValueError(f"size must be an odd integer >= 1, got {size!r}")
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError(f"sigma must be positive, got {sigma}")
    radius = size // 2
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    psf = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return psf / psf.sum()


def make_motion_psf(length=15, angle_degrees=0.0):
    """Normalised straight-line motion-blur PSF.

    ``length`` is the blur length in pixels (odd), ``angle_degrees`` the
    direction of motion measured counter-clockwise from the x axis.
    """
    if not isinstance(length, (int, np.integer)) or length < 1 or length % 2 == 0:
        raise ValueError(f"length must be an odd integer >= 1, got {length!r}")
    psf = np.zeros((length, length), dtype=np.float64)
    angle = np.deg2rad(angle_degrees)
    centre = length // 2
    half = (length - 1) / 2.0
    for t in np.linspace(-half, half, length):
        x = int(round(centre + t * np.cos(angle)))
        y = int(round(centre - t * np.sin(angle)))
        psf[y, x] += 1.0
    return psf / psf.sum()


def _fft_convolve_2d(image, psf):
    """Circular FFT convolution of a 2D image with a centred PSF."""
    psf_padded = np.zeros_like(image)
    ph, pw = psf.shape
    psf_padded[:ph, :pw] = psf
    psf_padded = np.roll(psf_padded, (-(ph // 2), -(pw // 2)), axis=(0, 1))
    spectrum = np.fft.fft2(image) * np.fft.fft2(psf_padded)
    return np.real(np.fft.ifft2(spectrum))


def apply_blur(image, psf):
    """Blur an image with a PSF (FFT convolution, same output shape)."""
    arr = _validate_image(image)
    psf = _validate_psf(psf)
    if arr.ndim == 2:
        return _fft_convolve_2d(arr, psf)
    return np.stack(
        [_fft_convolve_2d(arr[:, :, c], psf) for c in range(3)], axis=2
    )


def _rl_2d(blurred, psf, iterations):
    """Richardson-Lucy iteration on one channel."""
    estimate = np.clip(blurred.copy(), 0.0, None)
    if estimate.max() == 0.0:
        raise ValueError("blurred image must contain a positive value")
    psf_flipped = psf[::-1, ::-1]
    for _ in range(iterations):
        reblurred = _fft_convolve_2d(estimate, psf)
        ratio = blurred / np.maximum(reblurred, 1e-12)
        correction = _fft_convolve_2d(ratio, psf_flipped)
        estimate = np.clip(estimate * correction, 0.0, None)
    return estimate


def richardson_lucy(blurred, psf, iterations=20):
    """Deconvolve ``blurred`` with the known PSF (Richardson-Lucy).

    Returns a non-negative float64 image of the same shape.  More
    iterations sharpen further but eventually amplify noise, so stop
    once the PSNR against a reference stops improving (or at ~20-50
    iterations for noise-free blurs).
    """
    if not isinstance(iterations, (int, np.integer)) or iterations < 1:
        raise ValueError(
            f"iterations must be a positive integer, got {iterations!r}"
        )
    arr = _validate_image(blurred)
    psf = _validate_psf(psf)
    if arr.ndim == 2:
        return _rl_2d(arr, psf, iterations)
    return np.stack(
        [_rl_2d(arr[:, :, c], psf, iterations) for c in range(3)], axis=2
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
