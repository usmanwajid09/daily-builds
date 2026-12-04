"""Mertens exposure fusion, implemented from scratch (numpy only).

Blends a bracketed set of exposures of the same scene into one image
that keeps detail in both the shadows and the highlights. Each
exposure is scored per pixel on three quality measures (Mertens et
al., 2007) — contrast, saturation and how well-exposed the pixel is —
and the exposures are blended with Gaussian/Laplacian pyramids so the
blend is smooth and seam-free instead of a hard per-pixel switch.

All images are float arrays with values in ``[0, 1]``: 2D grayscale
or ``(H, W, 3)`` RGB. Images in the 0-255 range are rejected with a
``ValueError`` telling the caller to divide by 255 first.
"""

import numpy as np

__all__ = [
    "contrast_weight",
    "saturation_weight",
    "exposure_weight",
    "combined_weights",
    "gaussian_pyramid",
    "laplacian_pyramid",
    "reconstruct_laplacian_pyramid",
    "exposure_fusion",
]

# 5-tap binomial kernel [1, 4, 6, 4, 1] / 16, used for every blur in
# the pyramids. It is the standard Burt-Adelson smoothing kernel.
_KERNEL_1D = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0

# Rec. 601 luma weights, for turning an RGB image into one grey plane.
_LUMA = np.array([0.299, 0.587, 0.114])

_EPS = 1e-12


# --- validation -----------------------------------------------------------


def _validate_image(image, name="image"):
    """Return ``image`` as a float64 array in [0, 1], or raise ValueError."""
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array: {exc}") from exc
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"{name} must be 2D grayscale or (H, W, 3) RGB, "
            f"got shape {arr.shape}"
        )
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            f"{name} must have 3 channels for RGB, got shape {arr.shape}"
        )
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values (no NaN/inf)")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"{name} values must be in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}] "
            "(divide 0-255 images by 255 first)"
        )
    return arr


def _validate_images(images):
    """Return the exposure list as validated float64 arrays."""
    if isinstance(images, np.ndarray):
        raise ValueError(
            "images must be a sequence of at least 2 images, "
            "not a single array"
        )
    try:
        images = list(images)
    except TypeError as exc:
        raise ValueError("images must be a sequence of images") from exc
    if len(images) < 2:
        raise ValueError(
            f"exposure fusion needs at least 2 images, got {len(images)}"
        )
    arrays = [_validate_image(img, f"images[{i}]") for i, img in enumerate(images)]
    shape = arrays[0].shape
    for i, arr in enumerate(arrays[1:], start=1):
        if arr.shape != shape:
            raise ValueError(
                f"all images must have the same shape: images[0] is "
                f"{shape}, images[{i}] is {arr.shape}"
            )
    return arrays


def _validate_levels(levels):
    if isinstance(levels, bool) or not isinstance(levels, (int, np.integer)):
        raise ValueError(f"levels must be an integer >= 1, got {levels!r}")
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")
    return int(levels)


def _validate_positive(value, name):
    if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return float(value)


def _to_grey(image):
    """Return the 2D grey plane of an image (luma for RGB, itself if 2D)."""
    if image.ndim == 2:
        return image
    return image @ _LUMA


# --- separable convolution with replicate padding -------------------------


def _convolve_1d(image, kernel, axis):
    """Convolve a 2D array along ``axis`` with replicate padding."""
    pad = len(kernel) // 2
    padded = np.pad(image, [(pad, pad) if a == axis else (0, 0) for a in (0, 1)],
                    mode="edge")
    out = np.zeros_like(image)
    for i, k in enumerate(kernel):
        if axis == 0:
            out += k * padded[i:i + image.shape[0], :]
        else:
            out += k * padded[:, i:i + image.shape[1]]
    return out


def _blur(image):
    """Separable 5-tap Gaussian blur of a 2D array."""
    return _convolve_1d(_convolve_1d(image, _KERNEL_1D, axis=1), _KERNEL_1D, axis=0)


# --- Mertens weight maps --------------------------------------------------


def contrast_weight(image):
    """Per-pixel contrast weight: ``|Laplacian|`` of the grey image.

    Edges and texture score high; flat areas score near zero.
    Returns a 2D array with the image's ``(H, W)`` shape.
    """
    grey = _to_grey(_validate_image(image))
    laplacian = np.array([[0.0, 1.0, 0.0],
                          [1.0, -4.0, 1.0],
                          [0.0, 1.0, 0.0]])
    padded = np.pad(grey, 1, mode="edge")
    out = np.zeros_like(grey)
    for di in range(3):
        for dj in range(3):
            k = laplacian[di, dj]
            if k:
                out += k * padded[di:di + grey.shape[0], dj:dj + grey.shape[1]]
    return np.abs(out)


def saturation_weight(image):
    """Per-pixel saturation weight: std across the RGB channels.

    Colourful pixels score high; grey pixels score near zero. A
    grayscale image has no colour information, so it scores 1
    everywhere. Returns a 2D array with the image's ``(H, W)`` shape.
    """
    arr = _validate_image(image)
    if arr.ndim == 2:
        return np.ones(arr.shape, dtype=np.float64)
    return arr.std(axis=2)


def exposure_weight(image, sigma=0.2):
    """Per-pixel well-exposedness weight: Gaussian around 0.5.

    Pixels near mid-grey score ~1; clipped blacks and blown-out whites
    score near 0. For RGB the per-channel Gaussians are multiplied, so
    a pixel counts as well-exposed only if all channels are. ``sigma``
    must be > 0. Returns a 2D array with the image's ``(H, W)`` shape.
    """
    sigma = _validate_positive(sigma, "sigma")
    arr = _validate_image(image)
    gauss = np.exp(-((arr - 0.5) ** 2) / (2.0 * sigma * sigma))
    if arr.ndim == 2:
        return gauss
    return gauss.prod(axis=2)


def combined_weights(images, wc=1.0, ws=1.0, we=1.0):
    """Combine the three Mertens weights for each exposure.

    ``W_k = C_k**wc * S_k**ws * E_k**we``, then normalised per pixel so
    the weights sum to 1 across exposures. Returns a list of 2D arrays
    with shape ``(H, W)``, one per exposure.
    """
    wc = _validate_positive(wc, "wc")
    ws = _validate_positive(ws, "ws")
    we = _validate_positive(we, "we")
    arrays = _validate_images(images)
    weights = []
    for arr in arrays:
        w = (contrast_weight(arr) ** wc
             * saturation_weight(arr) ** ws
             * exposure_weight(arr) ** we)
        weights.append(w + _EPS)
    total = sum(weights)
    return [w / total for w in weights]


# --- pyramids -------------------------------------------------------------


def _downsample(image):
    """Blur, then keep every other row and column (ceil for odd sizes)."""
    return _blur(image)[::2, ::2]


def _upsample(image, target_shape):
    """Expand by inserting zeros, blur with the kernel x4, fit to target.

    The zero-inserted array has size ``2*n - 1`` per axis; it is then
    cropped or edge-padded to ``target_shape`` so odd-sized levels
    round-trip exactly.
    """
    h, w = image.shape
    up = np.zeros((2 * h - 1, 2 * w - 1), dtype=np.float64)
    up[::2, ::2] = image
    up = _convolve_1d(_convolve_1d(up, _KERNEL_1D * 4.0, axis=1),
                      _KERNEL_1D * 4.0, axis=0)
    th, tw = target_shape
    if up.shape[0] < th or up.shape[1] < tw:
        up = np.pad(up, ((0, max(0, th - up.shape[0])),
                         (0, max(0, tw - up.shape[1]))), mode="edge")
    return up[:th, :tw]


def gaussian_pyramid(image, levels):
    """Gaussian pyramid: ``levels`` 2D arrays, level 0 is the image.

    Each level is the previous one blurred and downsampled by 2.
    """
    levels = _validate_levels(levels)
    arr = _validate_image(image)
    if arr.ndim == 3:
        raise ValueError(
            "gaussian_pyramid expects a 2D array; pass one channel at a time"
        )
    pyramid = [arr]
    for _ in range(levels - 1):
        pyramid.append(_downsample(pyramid[-1]))
    return pyramid


def laplacian_pyramid(image, levels):
    """Laplacian pyramid: band-pass levels plus the smallest Gaussian.

    ``L[i] = G[i] - upsample(G[i+1])``; the last level is ``G[-1]``.
    Rebuilding with :func:`reconstruct_laplacian_pyramid` recovers the
    input (up to floating-point error).
    """
    levels = _validate_levels(levels)
    arr = _validate_image(image)
    if arr.ndim == 3:
        raise ValueError(
            "laplacian_pyramid expects a 2D array; pass one channel at a time"
        )
    gauss = gaussian_pyramid(arr, levels)
    pyramid = []
    for i in range(levels - 1):
        pyramid.append(gauss[i] - _upsample(gauss[i + 1], gauss[i].shape))
    pyramid.append(gauss[-1])
    return pyramid


def reconstruct_laplacian_pyramid(pyramid):
    """Collapse a Laplacian pyramid back to a single 2D image."""
    if not pyramid:
        raise ValueError("pyramid must contain at least one level")
    # Laplacian levels hold negative and out-of-[0, 1] values by
    # construction, so only shape/finiteness are checked here.
    levels = []
    for i, level in enumerate(pyramid):
        arr = np.asarray(level, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"pyramid level {i} must be a 2D array")
        if arr.size == 0:
            raise ValueError(f"pyramid level {i} must be non-empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"pyramid level {i} must contain only finite values")
        levels.append(arr)
    out = levels[-1]
    for level in reversed(levels[:-1]):
        out = level + _upsample(out, level.shape)
    return out


# --- fusion ---------------------------------------------------------------


def _pyramid_channels(image, levels, builder):
    """Apply a 2D pyramid builder to each channel; returns list of lists."""
    if image.ndim == 2:
        return [builder(image, levels)]
    return [builder(image[:, :, c], levels) for c in range(3)]


def exposure_fusion(images, levels=4):
    """Fuse a bracketed exposure stack into one image (Mertens, 2007).

    Weight maps go through Gaussian pyramids, the exposures through
    Laplacian pyramids; at each level the bands are blended with the
    matching weights and the result is collapsed back to full size.

    Returns a float64 array in ``[0, 1]`` with the input shape
    (``(H, W)`` grayscale or ``(H, W, 3)`` RGB).
    """
    levels = _validate_levels(levels)
    arrays = _validate_images(images)
    weights = combined_weights(arrays)
    weight_pyramids = [_pyramid_channels(w, levels, gaussian_pyramid)
                       for w in weights]
    image_pyramids = [_pyramid_channels(img, levels, laplacian_pyramid)
                      for img in arrays]

    n_channels = 1 if arrays[0].ndim == 2 else 3
    fused_channels = []
    for c in range(n_channels):
        blended = []
        for level in range(levels):
            acc = np.zeros_like(image_pyramids[0][c][level])
            for k in range(len(arrays)):
                # Weight maps are 2D: one pyramid shared by all channels.
                w_pyr = (weight_pyramids[k][c] if len(weight_pyramids[k]) > 1
                         else weight_pyramids[k][0])
                acc += w_pyr[level] * image_pyramids[k][c][level]
            blended.append(acc)
        fused_channels.append(reconstruct_laplacian_pyramid(blended))

    if n_channels == 1:
        fused = fused_channels[0]
    else:
        fused = np.stack(fused_channels, axis=2)
    return np.clip(fused, 0.0, 1.0)
