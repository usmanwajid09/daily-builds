"""Lateral chromatic aberration correction (numpy + stdlib only).

Lateral chromatic aberration makes the red and blue channels of an
image appear radially magnified (or shrunk) relative to the green
channel, so bright edges show coloured fringes.  This module estimates
the radial scale factor of each colour channel from the image itself
and resamples the channels back into alignment with green.

Model: for a channel scaled by factor ``s`` about the image centre,
an output pixel at offset ``d`` from the centre samples the input at
offset ``d / s``.  So ``s > 1`` expands the channel's content outward
and ``s < 1`` shrinks it toward the centre.  To *correct* a channel
that was magnified by ``m``, resample it with ``s = 1 / m``.

Estimation: for a grid of candidate scales, resample the channel and
score it against green with a gradient-weighted mean squared
difference, computed on edge/high-gradient pixels only (flat areas
carry no alignment information).  The scale with the lowest score
wins, refined by a parabolic fit around the grid minimum.
"""

import numpy as np

__all__ = [
    "apply_chromatic_aberration",
    "correct_chromatic_aberration",
    "estimate_scale",
    "resample_channel",
]

_CHANNEL_INDEX = {"red": 0, "green": 1, "blue": 2}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _validate_image(image):
    """Return ``image`` as a float64 array, raising ValueError if invalid."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(
            f"image must be an HxWx3 RGB array, got shape {arr.shape}"
        )
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("image must be non-empty (height and width > 0)")
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    return arr.astype(np.float64)


def _validate_channel_2d(channel):
    """Return ``channel`` as a float64 array, raising ValueError if invalid."""
    arr = np.asarray(channel)
    if arr.ndim != 2:
        raise ValueError(f"channel must be a 2D array, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("channel must be non-empty (height and width > 0)")
    if not np.isfinite(arr).all():
        raise ValueError("channel must contain only finite values")
    return arr.astype(np.float64)


def _validate_scale(scale):
    """Return ``scale`` as a float, raising ValueError if not positive."""
    try:
        s = float(scale)
    except (TypeError, ValueError):
        raise ValueError(f"scale must be a positive number, got {scale!r}")
    if not np.isfinite(s) or s <= 0:
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")
    return s


def _validate_centre(centre, height, width):
    """Return ``centre`` as a (row, col) float pair inside the image."""
    try:
        row, col = float(centre[0]), float(centre[1])
    except (TypeError, IndexError, ValueError):
        raise ValueError(
            f"centre must be a (row, col) pair, got {centre!r}"
        )
    if not (np.isfinite(row) and np.isfinite(col)):
        raise ValueError(f"centre must be finite, got {centre!r}")
    if not (0 <= row < height and 0 <= col < width):
        raise ValueError(
            f"centre {centre!r} is outside the {height}x{width} channel"
        )
    return row, col


def _image_centre(height, width):
    """Centre of an image as (row, col), midway between central pixels."""
    return ((height - 1) / 2.0, (width - 1) / 2.0)


def _restore_dtype(result, original):
    """Cast ``result`` back to the original image's dtype/range."""
    orig = np.asarray(original)
    if np.issubdtype(orig.dtype, np.integer):
        info = np.iinfo(orig.dtype)
        return np.clip(np.rint(result), info.min, info.max).astype(orig.dtype)
    if np.issubdtype(orig.dtype, np.bool_):
        return result > 0.5
    return result.astype(orig.dtype)


# ---------------------------------------------------------------------------
# Bilinear sampling
# ---------------------------------------------------------------------------

def _bilinear_sample(channel, rows, cols):
    """Sample a 2D ``channel`` at float coordinates, clamping at the edges.

    ``rows`` and ``cols`` are float arrays of the same shape; the result
    has that shape.  Coordinates outside the channel are clamped to the
    nearest edge pixel.
    """
    height, width = channel.shape
    r0 = np.floor(rows).astype(np.int64)
    c0 = np.floor(cols).astype(np.int64)
    r1 = r0 + 1
    c1 = c0 + 1
    fr = rows - r0
    fc = cols - c0
    r0c = np.clip(r0, 0, height - 1)
    r1c = np.clip(r1, 0, height - 1)
    c0c = np.clip(c0, 0, width - 1)
    c1c = np.clip(c1, 0, width - 1)
    v00 = channel[r0c, c0c]
    v01 = channel[r0c, c1c]
    v10 = channel[r1c, c0c]
    v11 = channel[r1c, c1c]
    return (
        v00 * (1.0 - fr) * (1.0 - fc)
        + v01 * (1.0 - fr) * fc
        + v10 * fr * (1.0 - fc)
        + v11 * fr * fc
    )


def resample_channel(channel, scale, centre):
    """Radially resample a 2D channel about ``centre`` by factor ``scale``.

    ``scale > 1`` expands the channel's content outward from the
    centre, ``scale < 1`` shrinks it toward the centre, and ``scale ==
    1`` returns (a copy of) the input.  Bilinear interpolation is used;
    samples that fall outside the channel are clamped to the edge.
    """
    arr = _validate_channel_2d(channel)
    scale = _validate_scale(scale)
    height, width = arr.shape
    crow, ccol = _validate_centre(centre, height, width)
    rows, cols = np.mgrid[0:height, 0:width].astype(np.float64)
    src_rows = crow + (rows - crow) / scale
    src_cols = ccol + (cols - ccol) / scale
    return _bilinear_sample(arr, src_rows, src_cols)


# ---------------------------------------------------------------------------
# Scale estimation
# ---------------------------------------------------------------------------

def _edge_weights(green):
    """Gradient-magnitude weights, zero everywhere except strong edges."""
    gy, gx = np.gradient(green)
    magnitude = np.hypot(gx, gy)
    peak = magnitude.max()
    if peak <= 0:
        raise ValueError(
            "cannot estimate scale: image has no edges "
            "(green channel is flat)"
        )
    # Keep only the strongest gradient pixels so flat areas, which
    # carry no alignment information, cannot dominate the score.
    threshold = 0.25 * peak
    weights = np.where(magnitude >= threshold, magnitude, 0.0)
    return weights


def _weighted_mse(resampled, green, weights):
    diff = resampled - green
    return float(np.sum(weights * diff * diff) / np.sum(weights))


def estimate_scale(image, channel="red"):
    """Estimate the radial scale that best aligns ``channel`` with green.

    ``channel`` must be ``'red'`` or ``'blue'``.  A grid of candidate
    scales from 0.98 to 1.02 (step 0.001) is tried; for each, the
    channel is resampled about the image centre and scored against
    green by gradient-weighted mean squared difference on edge pixels
    only.  The best grid scale is refined by a parabolic fit.  The
    returned scale is the *correction* factor: resampling the channel
    by it brings it into alignment with green.  (A channel that was
    magnified by ``m`` is corrected by a scale of ``1 / m``.)
    """
    if channel not in ("red", "blue"):
        raise ValueError(
            f"channel must be 'red' or 'blue', got {channel!r}"
        )
    img = _validate_image(image)
    height, width, _ = img.shape
    centre = _image_centre(height, width)
    target = img[:, :, _CHANNEL_INDEX[channel]]
    green = img[:, :, 1]
    weights = _edge_weights(green)

    scales = np.arange(0.98, 1.0201, 0.001)
    scores = np.array(
        [
            _weighted_mse(resample_channel(target, s, centre), green, weights)
            for s in scales
        ]
    )
    best = int(np.argmin(scores))

    # Parabolic refinement around the grid minimum for sub-grid accuracy.
    if 0 < best < len(scales) - 1:
        y0, y1, y2 = scores[best - 1], scores[best], scores[best + 1]
        denom = y0 - 2.0 * y1 + y2
        if denom > 0:
            offset = 0.5 * (y0 - y2) / denom
            offset = float(np.clip(offset, -1.0, 1.0))
            return float(scales[best] + offset * 0.001)
    return float(scales[best])


# ---------------------------------------------------------------------------
# Correction and synthetic aberration
# ---------------------------------------------------------------------------

def correct_chromatic_aberration(image):
    """Correct lateral chromatic aberration in an HxWx3 RGB image.

    Estimates the radial scale of the red and blue channels relative
    to green, resamples each about the image centre by its estimated
    scale, and leaves green unchanged.

    Returns ``(corrected_image, scales_dict)`` where ``scales_dict``
    is ``{'red': s_r, 'blue': s_b}`` and the corrected image has the
    same shape and dtype as the input.
    """
    img = _validate_image(image)
    height, width, _ = img.shape
    centre = _image_centre(height, width)
    red_scale = estimate_scale(img, "red")
    blue_scale = estimate_scale(img, "blue")
    corrected = img.copy()
    corrected[:, :, 0] = resample_channel(img[:, :, 0], red_scale, centre)
    corrected[:, :, 2] = resample_channel(img[:, :, 2], blue_scale, centre)
    return _restore_dtype(corrected, image), {
        "red": red_scale,
        "blue": blue_scale,
    }


def apply_chromatic_aberration(image, red_scale, blue_scale):
    """Synthetically shift the red/blue channels radially (for demo/tests).

    Resamples the red channel by ``red_scale`` and the blue channel by
    ``blue_scale`` about the image centre; green is unchanged.  A scale
    above 1 magnifies that channel's content outward (the usual
    chromatic-aberration direction), below 1 shrinks it.  To undo an
    aberration applied with scale ``m``, correct with ``1 / m``.
    Returns an image with the same shape and dtype as the input.
    """
    img = _validate_image(image)
    red_scale = _validate_scale(red_scale)
    blue_scale = _validate_scale(blue_scale)
    height, width, _ = img.shape
    centre = _image_centre(height, width)
    aberrated = img.copy()
    aberrated[:, :, 0] = resample_channel(img[:, :, 0], red_scale, centre)
    aberrated[:, :, 2] = resample_channel(img[:, :, 2], blue_scale, centre)
    return _restore_dtype(aberrated, image)
