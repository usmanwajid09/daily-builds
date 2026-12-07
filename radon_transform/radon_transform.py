"""Radon transform from scratch (numpy only).

The Radon transform of an image is the set of its line-integral
projections: for each angle, sum the image along parallel lines.
Here each projection is computed the direct way -- rotate the image
by the (negated) angle with bilinear interpolation, then sum along
rows.  Stacking the 1-D projections for many angles gives the
*sinogram*, the raw data a CT scanner produces.

Angle convention: ``radon_transform(image, [theta])[0]`` is the
profile obtained by rotating the image by ``-theta`` degrees and
summing along rows (axis 1).  A long thin bar created by rotating a
horizontal bar by ``+theta`` therefore gives its sharpest (highest
variance) profile at exactly ``theta``, which is how
:func:`estimate_bar_angle` recovers a bar's orientation.
"""

import numpy as np


def _validate_image(image):
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"image must be 2D (H, W), got shape {img.shape}")
    if img.size == 0 or 0 in img.shape:
        raise ValueError("image must be non-empty")
    if not np.all(np.isfinite(img)):
        raise ValueError("image must contain only finite values")
    return img


def _validate_angles(angles_deg):
    angles = np.asarray(angles_deg, dtype=np.float64)
    if angles.ndim != 1 or angles.size == 0:
        raise ValueError("angles_deg must be a non-empty 1D sequence of angles")
    if not np.all(np.isfinite(angles)):
        raise ValueError("angles_deg must contain only finite values")
    return angles


def rotate_image(image, angle_deg, fill=0.0):
    """Rotate a 2D image about its centre by ``angle_deg`` degrees.

    Bilinear interpolation, output shape equals input shape, samples
    outside the image take ``fill``.  Positive angles rotate the
    content counter-clockwise in image coordinates with the y axis
    pointing down (i.e. a horizontal bar tilts so its right end moves
    down for a positive angle -- see module docstring convention).
    """
    img = _validate_image(image)
    angle = float(angle_deg)
    if not np.isfinite(angle):
        raise ValueError("angle_deg must be finite")
    if not np.isfinite(fill):
        raise ValueError("fill must be finite")
    h, w = img.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xx - cx, yy - cy
    theta = np.deg2rad(angle)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    # Inverse mapping: where in the source does each output pixel come from?
    src_x = cx + dx * cos_t + dy * sin_t
    src_y = cy - dx * sin_t + dy * cos_t
    x0 = np.floor(src_x).astype(np.int64)
    y0 = np.floor(src_y).astype(np.int64)
    fx = src_x - x0
    fy = src_y - y0
    out = np.full((h, w), float(fill), dtype=np.float64)
    for oy, ox, weight in (
        (0, 0, (1 - fx) * (1 - fy)),
        (0, 1, fx * (1 - fy)),
        (1, 0, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        ys, xs = y0 + oy, x0 + ox
        inside = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
        contrib = np.where(inside, img[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)], fill)
        out += weight * contrib if fill == 0.0 else weight * (contrib - fill)
    return out


def radon_transform(image, angles_deg):
    """Return the sinogram: one row-sum projection per angle.

    Shape ``(len(angles_deg), H)`` for an ``(H, W)`` image; row ``i``
    is ``rotate_image(image, -angles_deg[i]).sum(axis=1)``.
    """
    img = _validate_image(image)
    angles = _validate_angles(angles_deg)
    return np.stack([rotate_image(img, -a).sum(axis=1) for a in angles])


def estimate_bar_angle(image, angles_deg=None):
    """Estimate a bar/line phantom's orientation in degrees.

    The projection profile has maximum variance when the summation
    lines run along the bar, so the angle whose profile variance is
    largest is returned.  Defaults to scanning 0..179 in 1-degree steps.
    """
    img = _validate_image(image)
    if angles_deg is None:
        angles_deg = np.arange(180, dtype=np.float64)
    angles = _validate_angles(angles_deg)
    sinogram = radon_transform(img, angles)
    variances = sinogram.var(axis=1)
    return float(angles[int(np.argmax(variances))])


def make_bar_phantom(size=128, angle_deg=35.0, length=90, thickness=8):
    """Synthetic phantom: a bright bar of ``length`` x ``thickness``
    pixels centred in a ``size`` x ``size`` black image, rotated by
    ``angle_deg`` (same convention as :func:`rotate_image`)."""
    if not isinstance(size, (int, np.integer)) or size < 8:
        raise ValueError("size must be an integer >= 8")
    if not np.isfinite(angle_deg):
        raise ValueError("angle_deg must be finite")
    if not (1 <= length <= size):
        raise ValueError("length must be between 1 and size")
    if not (1 <= thickness <= size):
        raise ValueError("thickness must be between 1 and size")
    img = np.zeros((size, size), dtype=np.float64)
    cy = size // 2
    x0 = (size - length) // 2
    img[cy - thickness // 2: cy - thickness // 2 + thickness, x0: x0 + length] = 1.0
    return rotate_image(img, angle_deg)
