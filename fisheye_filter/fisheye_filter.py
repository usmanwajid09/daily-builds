"""Fisheye / barrel radial distortion of an image array (numpy).

For each output pixel at normalised radius ``r`` from the centre
(``r = 1`` at the farthest corner) the source is sampled at radius

    r_src = r * (1 + strength * r**2) / (1 + strength)    strength >= 0
    r_src = r * (1 + a) / (1 + a * r**2),  a = -strength  strength < 0

With ``strength > 0`` the centre is magnified and features are pushed
outward, compressing toward the edges -- the classic fisheye/barrel
look.  ``strength = 0`` is the identity.  Negative strength (down to
just above ``-1``) gives the opposite pincushion effect: the centre
shrinks, content is pulled inward, and pixels near the edge
midpoints sample outside the image, where ``fill`` is used.  Both
mappings keep the farthest corner fixed and are monotonic in ``r``
(no folding).  Sampling is bilinear, so edges stay smooth instead of
stair-stepping.

Images are float arrays in ``[0, 1]``, either ``H x W`` (greyscale)
or ``H x W x C`` with ``C`` in ``{1, 3, 4}``.  The input is never
modified and the output has the same shape, dtype ``float64``.
"""

import math

import numpy as np

__all__ = ["fisheye_filter", "barrel_distort", "pincushion_distort"]

MAX_STRENGTH = 5.0


def _validate_image(image):
    if image is None or isinstance(image, (str, bytes)):
        raise ValueError("image must be a numeric HxW or HxWxC array")
    try:
        raw = np.asarray(image)
    except (ValueError, TypeError):
        raise ValueError("image must be a numeric HxW or HxWxC array") \
            from None
    if raw.dtype == object or raw.dtype.kind not in "fiu":
        raise ValueError("image must contain real numbers "
                         "(floats in [0, 1])")
    if raw.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {raw.shape}")
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError("image must be non-empty")
    if raw.ndim == 3 and raw.shape[2] not in (1, 3, 4):
        raise ValueError(
            f"image channels must be 1, 3 or 4, got {raw.shape[2]}")
    img = raw.astype(np.float64)
    if not np.isfinite(img).all():
        raise ValueError("image values must be finite (no NaN or inf)")
    if img.min() < 0.0 or img.max() > 1.0:
        raise ValueError(
            f"image values must lie in [0, 1], got range "
            f"[{img.min():g}, {img.max():g}] (scale uint8 images by 255)")
    return img


def _validate_strength(strength):
    if isinstance(strength, bool) \
            or not isinstance(strength, (int, float)) \
            or not math.isfinite(strength):
        raise ValueError(f"strength must be a finite number, got {strength!r}")
    if not -1.0 < strength <= MAX_STRENGTH:
        raise ValueError(
            f"strength must lie in (-1, {MAX_STRENGTH:g}], got {strength:g}; "
            "positive is fisheye/barrel, negative is pincushion")
    return float(strength)


def _validate_center(center, width, height):
    if center is None:
        return (width - 1) / 2.0, (height - 1) / 2.0
    if isinstance(center, (str, bytes)):
        raise ValueError("center must be an (x, y) pair in pixel coordinates")
    try:
        cx, cy = center
    except (TypeError, ValueError):
        raise ValueError(
            "center must be an (x, y) pair in pixel coordinates") from None
    for name, value, limit in (("x", cx, width), ("y", cy, height)):
        if isinstance(value, bool) \
                or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            raise ValueError(f"center {name} must be a finite number, "
                             f"got {value!r}")
        if not 0.0 <= value <= limit - 1:
            raise ValueError(
                f"center {name}={value:g} is outside the image "
                f"(0..{limit - 1})")
    return float(cx), float(cy)


def _bilinear(img, src_x, src_y, fill):
    """Sample ``img`` (H x W x C) at float coords; ``fill`` outside."""
    height, width = img.shape[:2]
    x0 = np.floor(src_x).astype(int)
    y0 = np.floor(src_y).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    wx = (src_x - x0)[..., None]
    wy = (src_y - y0)[..., None]

    def corner(xs, ys):
        inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        values = img[np.clip(ys, 0, height - 1), np.clip(xs, 0, width - 1)]
        return np.where(inside[..., None], values, fill)

    top = corner(x0, y0) * (1 - wx) + corner(x1, y0) * wx
    bottom = corner(x0, y1) * (1 - wx) + corner(x1, y1) * wx
    return top * (1 - wy) + bottom * wy


def fisheye_filter(image, strength=0.5, center=None, fill=0.0):
    """Apply fisheye/barrel distortion and return a new float64 array.

    ``strength`` > 0 magnifies the centre (fisheye), 0 is the identity
    and negative values give pincushion distortion.  ``center`` is an
    ``(x, y)`` pixel coordinate (default: image centre); the pixel at
    the exact centre is unchanged.  ``fill`` in ``[0, 1]`` is used
    where the mapping samples outside the image.
    """
    img = _validate_image(image)
    strength = _validate_strength(strength)
    if isinstance(fill, bool) or not isinstance(fill, (int, float)) \
            or not math.isfinite(fill) or not 0.0 <= fill <= 1.0:
        raise ValueError(f"fill must lie in [0, 1], got {fill!r}")
    height, width = img.shape[:2]
    cx, cy = _validate_center(center, width, height)
    if strength == 0.0:
        return img.copy()

    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    dx, dy = xs - cx, ys - cy
    # Normalise so the farthest corner sits at r = 1; then a positive
    # strength never samples outside the frame.
    scale = max(math.hypot(cx, cy), math.hypot(width - 1 - cx, cy),
                math.hypot(cx, height - 1 - cy),
                math.hypot(width - 1 - cx, height - 1 - cy))
    if scale == 0:  # single pixel image
        return img.copy()
    r2 = (dx ** 2 + dy ** 2) / scale ** 2
    if strength > 0:
        factor = (1.0 + strength * r2) / (1.0 + strength)
    else:
        a = -strength
        factor = (1.0 + a) / (1.0 + a * r2)
    src_x = cx + dx * factor
    src_y = cy + dy * factor

    work = img if img.ndim == 3 else img[..., None]
    out = _bilinear(work, src_x, src_y, float(fill))
    out = np.clip(out, 0.0, 1.0)
    return out if img.ndim == 3 else out[..., 0]


def barrel_distort(image, strength=0.5, center=None, fill=0.0):
    """Alias emphasising the barrel look; ``strength`` must be >= 0."""
    strength = _validate_strength(strength)
    if strength < 0:
        raise ValueError("barrel_distort needs strength >= 0; "
                         "use pincushion_distort for the opposite effect")
    return fisheye_filter(image, strength=strength, center=center, fill=fill)


def pincushion_distort(image, strength=0.5, center=None, fill=0.0):
    """Opposite of barrel: centre shrinks, edges stretch outward.

    ``strength`` here is a positive magnitude in ``[0, 1)``.
    """
    if isinstance(strength, bool) \
            or not isinstance(strength, (int, float)) \
            or not math.isfinite(strength) or not 0.0 <= strength < 1.0:
        raise ValueError(
            f"pincushion strength must lie in [0, 1), got {strength!r}")
    return fisheye_filter(image, strength=-float(strength),
                          center=center, fill=fill)
