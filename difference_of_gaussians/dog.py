"""Difference-of-Gaussians (DoG) blob/edge response, from scratch (numpy only).

The DoG filter subtracts a wide Gaussian blur from a narrow one::

    DoG(image) = blur(image, sigma1) - blur(image, sigma2),  sigma2 > sigma1

It approximates the (negated) Laplacian of Gaussian, so it is the
workhorse behind SIFT-style scale-space extrema detection: a bright
blob on a dark background gives a positive peak at its centre, a dark
blob gives a negative trough, flat regions give ~0, and the response
is strongest when the blob size matches the sigmas.  Zero crossings of
the response trace edges.

Images are 2D grayscale numpy arrays.  Float images in ``[0, 1]`` and
``uint8`` images in ``[0, 255]`` are both accepted; the response simply
scales with the image amplitude (thresholds must be chosen to match).
All computation is float64 with replicate (edge) padding, so flat
regions stay flat right up to the border.
"""

import numpy as np


def _validate_image(image):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    return arr


def _validate_sigma(sigma, name="sigma"):
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float, np.floating)):
        raise ValueError(f"{name} must be a positive number, got {sigma!r}")
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"{name} must be a positive number, got {sigma}")
    return sigma


def gaussian_kernel1d(sigma, radius=None):
    """Return a normalised 1D Gaussian kernel for ``sigma``.

    ``radius`` defaults to ``ceil(3 * sigma)`` (covers +/-3 sigma).
    The kernel has length ``2 * radius + 1``, is symmetric, positive,
    and sums to 1.
    """
    sigma = _validate_sigma(sigma)
    if radius is None:
        radius = int(np.ceil(3 * sigma))
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)):
        raise ValueError(f"radius must be a non-negative integer, got {radius!r}")
    radius = int(radius)
    if radius < 0:
        raise ValueError(f"radius must be a non-negative integer, got {radius}")
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def _convolve_axis(image, kernel, axis):
    radius = len(kernel) // 2
    if radius == 0:
        return image * kernel[0]
    pad = [(0, 0), (0, 0)]
    pad[axis] = (radius, radius)
    padded = np.pad(image, pad, mode="edge")
    out = np.zeros_like(image)
    for i, weight in enumerate(kernel):
        if axis == 0:
            out += weight * padded[i:i + image.shape[0], :]
        else:
            out += weight * padded[:, i:i + image.shape[1]]
    return out


def gaussian_blur(image, sigma):
    """Return ``image`` blurred by a separable Gaussian of ``sigma``.

    Separable convolution (rows then columns) with replicate padding;
    the output has the same shape as the input.  A constant image is
    returned unchanged.
    """
    arr = _validate_image(image)
    kernel = gaussian_kernel1d(sigma)
    return _convolve_axis(_convolve_axis(arr, kernel, axis=1), kernel, axis=0)


def dog_response(image, sigma1=1.0, sigma2=1.6):
    """Return ``blur(image, sigma1) - blur(image, sigma2)``.

    Requires ``0 < sigma1 < sigma2``.  Bright blobs give a positive
    response at their centre, dark blobs a negative one, and flat
    regions ~0.  The classic SIFT ratio is ``sigma2 / sigma1 ~= 1.6``.
    """
    arr = _validate_image(image)
    sigma1 = _validate_sigma(sigma1, "sigma1")
    sigma2 = _validate_sigma(sigma2, "sigma2")
    if sigma2 <= sigma1:
        raise ValueError(
            f"sigma2 must be greater than sigma1, got sigma1={sigma1}, sigma2={sigma2}"
        )
    return gaussian_blur(arr, sigma1) - gaussian_blur(arr, sigma2)


def zero_crossings(response):
    """Return a boolean map of sign-change (edge) locations.

    A pixel is marked when its response and a right/down neighbour have
    opposite strict signs.  Exact zeros are not crossings.
    """
    arr = _validate_image(response)
    out = np.zeros(arr.shape, dtype=bool)
    if arr.shape[1] > 1:
        out[:, :-1] |= arr[:, :-1] * arr[:, 1:] < 0
    if arr.shape[0] > 1:
        out[:-1, :] |= arr[:-1, :] * arr[1:, :] < 0
    return out


def _passes_edge_test(resp, row, col, edge_ratio):
    """SIFT Hessian edge rejection at a (sign-normalised) maximum."""
    dxx = resp[row, col - 1] - 2 * resp[row, col] + resp[row, col + 1]
    dyy = resp[row - 1, col] - 2 * resp[row, col] + resp[row + 1, col]
    dxy = 0.25 * (resp[row + 1, col + 1] - resp[row + 1, col - 1]
                  - resp[row - 1, col + 1] + resp[row - 1, col - 1])
    trace = dxx + dyy
    det = dxx * dyy - dxy ** 2
    if det <= 0:
        return False  # saddle / edge-like, not a blob peak
    return trace ** 2 / det < (edge_ratio + 1) ** 2 / edge_ratio


def detect_blobs(image, sigmas=(1.0, 1.6, 2.56, 4.1), ratio=1.6,
                 threshold=0.05, polarity="bright", edge_ratio=10.0,
                 nms_factor=3.0):
    """Detect blobs as scale-space extrema of the DoG response.

    For each ``sigma`` in ``sigmas`` the response
    ``blur(sigma) - blur(ratio * sigma)`` is computed; a pixel is a
    blob when it is a strict local extremum in its 3x3 neighbourhood
    and against the adjacent scales, with ``|response| >= threshold``.
    Edge-like extrema (e.g. along the rim of a hard-edged disc) are
    rejected with SIFT's Hessian test: with principal-curvature ratio
    ``r = edge_ratio``, an extremum is kept only when
    ``trace(H)**2 / det(H) < (r + 1)**2 / r``.  Pass
    ``edge_ratio=None`` to disable that rejection.

    Args:
        image: 2D grayscale array (float 0-1 or uint8 0-255; scale
            ``threshold`` to the amplitude).
        sigmas: strictly increasing positive scales to scan.
        ratio: sigma ratio for each DoG pair, must be > 1.
        threshold: minimum absolute response, must be >= 0.
        polarity: ``"bright"`` (positive peaks), ``"dark"`` (negative
            troughs) or ``"both"``.
        edge_ratio: maximum principal-curvature ratio, > 1, or None.
        nms_factor: greedy non-maximum suppression radius, in units
            of the larger blob's sigma.  A hard-edged disc produces
            many rim extrema around one true centre; the strongest
            detection suppresses weaker ones within
            ``nms_factor * sigma`` pixels.  ``0`` disables suppression.

    Returns:
        List of ``(row, col, sigma, response)`` sorted by descending
        ``|response|``.  Border pixels are never reported.
    """
    arr = _validate_image(image)
    if polarity not in ("bright", "dark", "both"):
        raise ValueError(f"polarity must be 'bright', 'dark' or 'both', got {polarity!r}")
    ratio = _validate_sigma(ratio, "ratio")
    if ratio <= 1:
        raise ValueError(f"ratio must be greater than 1, got {ratio}")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)):
        raise ValueError(f"threshold must be a non-negative number, got {threshold!r}")
    threshold = float(threshold)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError(f"threshold must be a non-negative number, got {threshold}")
    try:
        sigmas = [_validate_sigma(s, "sigma") for s in sigmas]
    except TypeError:
        raise ValueError(f"sigmas must be a sequence of positive numbers, got {sigmas!r}") from None
    if not sigmas:
        raise ValueError("sigmas must not be empty")
    if any(b <= a for a, b in zip(sigmas, sigmas[1:])):
        raise ValueError(f"sigmas must be strictly increasing, got {sigmas}")
    if edge_ratio is not None:
        if isinstance(edge_ratio, bool) or not isinstance(
                edge_ratio, (int, float, np.floating)):
            raise ValueError(f"edge_ratio must be a number > 1 or None, got {edge_ratio!r}")
        edge_ratio = float(edge_ratio)
        if not np.isfinite(edge_ratio) or edge_ratio <= 1:
            raise ValueError(f"edge_ratio must be a number > 1 or None, got {edge_ratio}")
    if isinstance(nms_factor, bool) or not isinstance(
            nms_factor, (int, float, np.floating)):
        raise ValueError(f"nms_factor must be a non-negative number, got {nms_factor!r}")
    nms_factor = float(nms_factor)
    if not np.isfinite(nms_factor) or nms_factor < 0:
        raise ValueError(f"nms_factor must be a non-negative number, got {nms_factor}")
    if arr.shape[0] < 3 or arr.shape[1] < 3:
        return []

    # Sign-flip for dark blobs so one maxima search serves both.
    signs = {"bright": [1.0], "dark": [-1.0], "both": [1.0, -1.0]}[polarity]
    stack = np.stack([dog_response(arr, s, ratio * s) for s in sigmas])
    blobs = []
    for sign in signs:
        signed = sign * stack
        for si, sigma in enumerate(sigmas):
            resp = signed[si]
            centre = resp[1:-1, 1:-1]
            is_max = centre >= threshold
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    is_max &= centre > resp[1 + dr:resp.shape[0] - 1 + dr,
                                            1 + dc:resp.shape[1] - 1 + dc]
            for sj in (si - 1, si + 1):
                if 0 <= sj < len(sigmas):
                    is_max &= centre > signed[sj][1:-1, 1:-1]
            rows, cols = np.nonzero(is_max)
            for r, c in zip(rows, cols):
                r, c = int(r + 1), int(c + 1)
                if edge_ratio is not None and not _passes_edge_test(
                        resp, r, c, edge_ratio):
                    continue
                blobs.append((r, c, float(sigma), float(stack[si, r, c])))
    blobs.sort(key=lambda b: -abs(b[3]))
    if nms_factor == 0:
        return blobs
    kept = []
    for blob in blobs:
        suppressed = any(
            (blob[0] - other[0]) ** 2 + (blob[1] - other[1]) ** 2
            <= (nms_factor * max(blob[2], other[2])) ** 2
            for other in kept)
        if not suppressed:
            kept.append(blob)
    return kept
