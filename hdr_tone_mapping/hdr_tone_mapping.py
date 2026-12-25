"""HDR tone mapping with numpy: float HDR in, displayable LDR out.

An HDR image stores linear radiance, so values routinely run from
near 0 to hundreds or thousands; a screen wants ``[0, 1]``.  Tone
mapping compresses that range while keeping the picture readable.

Operators provided:

- ``reinhard`` — the classic global operator ``L / (1 + L)`` applied
  to luminance (colour channels are scaled by the same ratio, so hue
  is preserved).  With ``white_point`` the extended form maps that
  luminance exactly to 1.
- ``exponential`` — ``1 - exp(-exposure * L)``, a filmic-feeling
  shoulder with no hard clipping.
- ``local_reinhard`` — a local-ish base/detail split: luminance is
  divided by a box-blurred copy of itself, the blurred "base" is
  compressed with Reinhard and the "detail" ratio is multiplied back,
  so bright windows stop flattening the rest of the room.
- ``gamma_correct`` — display gamma, applied after mapping.
- ``tone_map`` — one-call dispatcher over the above.

Input is a non-negative finite float array, ``H x W`` or ``H x W x C``
with ``C`` in {1, 3}.  Output is a new float array of the same shape
in ``[0, 1]``; the input is never modified.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "luminance",
    "log_average_luminance",
    "reinhard",
    "exponential",
    "local_reinhard",
    "gamma_correct",
    "tone_map",
]

_LUMA = np.array([0.2126, 0.7152, 0.0722])  # Rec. 709
_METHODS = ("reinhard", "exponential", "local")


def _validate_image(image, *, allow_above_one=True):
    if isinstance(image, np.ndarray) and image.dtype == object:
        raise ValueError("image must be a numeric array, got dtype object")
    try:
        arr = np.asarray(image, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"image must be a numeric array: {exc}") from exc
    if arr.ndim not in (2, 3):
        raise ValueError(f"image must be HxW or HxWxC, got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError(f"image must be non-empty, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        raise ValueError(
            f"image must have 1 or 3 channels, got {arr.shape[2]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if arr.min() < 0.0:
        raise ValueError(
            f"HDR values must be non-negative, got minimum {arr.min():.4g}")
    if not allow_above_one and arr.max() > 1.0:
        raise ValueError(
            f"values must lie in [0, 1], got maximum {arr.max():.4g}")
    return arr


def _validate_positive(value, name, high=None):
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value}")
    if high is not None and value > high:
        raise ValueError(f"{name} must be at most {high}, got {value}")
    return value


def luminance(image):
    """Rec. 709 luminance as an ``H x W`` array (greyscale passes through)."""
    arr = _validate_image(image)
    if arr.ndim == 2:
        return arr.copy()
    if arr.shape[2] == 1:
        return arr[..., 0].copy()
    return arr @ _LUMA


def log_average_luminance(image, delta=1e-6):
    """Geometric-mean luminance, the usual scene-brightness estimate."""
    delta = _validate_positive(delta, "delta")
    lum = luminance(image)
    return float(np.exp(np.mean(np.log(delta + lum))))


def _apply_luminance(arr, lum, mapped):
    """Scale colour by mapped/original luminance, preserving hue."""
    if arr.ndim == 2:
        return np.clip(mapped, 0.0, 1.0)
    ratio = np.where(lum > 0.0, mapped / np.maximum(lum, 1e-300), 0.0)
    return np.clip(arr * ratio[..., None], 0.0, 1.0)


def reinhard(image, exposure=1.0, white_point=None):
    """Global Reinhard operator on luminance.

    ``mapped = L' / (1 + L')`` with ``L' = exposure * L``.  If
    ``white_point`` is given, the extended form
    ``L' * (1 + L' / W^2) / (1 + L')`` is used, so luminance
    ``white_point / exposure`` maps exactly to 1 and brighter values
    clip.  ``white_point`` is expressed in exposed-luminance units.
    """
    arr = _validate_image(image)
    exposure = _validate_positive(exposure, "exposure")
    lum = luminance(arr)
    scaled = exposure * lum
    if white_point is None:
        mapped = scaled / (1.0 + scaled)
    else:
        white = _validate_positive(white_point, "white_point")
        mapped = scaled * (1.0 + scaled / white ** 2) / (1.0 + scaled)
    return _apply_luminance(arr, lum, mapped)


def exponential(image, exposure=1.0):
    """Exponential operator ``1 - exp(-exposure * L)`` on luminance."""
    arr = _validate_image(image)
    exposure = _validate_positive(exposure, "exposure")
    lum = luminance(arr)
    mapped = 1.0 - np.exp(-exposure * lum)
    return _apply_luminance(arr, lum, mapped)


def _box_blur_2d(arr, radius):
    """Separable box blur with edge padding, via cumulative sums."""
    out = arr
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="edge")
        csum = np.cumsum(padded, axis=axis)
        zero_pad = [(0, 0), (0, 0)]
        zero_pad[axis] = (1, 0)
        csum = np.pad(csum, zero_pad, mode="constant")
        width = 2 * radius + 1
        hi = [slice(None), slice(None)]
        lo = [slice(None), slice(None)]
        hi[axis] = slice(width, width + out.shape[axis])
        lo[axis] = slice(0, out.shape[axis])
        out = (csum[tuple(hi)] - csum[tuple(lo)]) / width
    return out


def local_reinhard(image, exposure=1.0, radius=8, detail_strength=1.0):
    """Local-ish tone mapping via a base/detail decomposition.

    The blurred luminance ("base") is compressed with Reinhard; the
    per-pixel detail ratio ``L / base`` is raised to
    ``detail_strength`` (0 = purely global look on the base,
    1 = full local contrast) and multiplied back.  A uniform image
    therefore maps exactly like global Reinhard.
    """
    arr = _validate_image(image)
    exposure = _validate_positive(exposure, "exposure")
    if isinstance(radius, bool) or not isinstance(radius, (int, np.integer)):
        raise ValueError(f"radius must be an integer, got {radius!r}")
    if radius < 1:
        raise ValueError(f"radius must be at least 1, got {radius}")
    if isinstance(detail_strength, bool) or not isinstance(
            detail_strength, (int, float, np.integer, np.floating)):
        raise ValueError(
            f"detail_strength must be a number, got {detail_strength!r}")
    detail_strength = float(detail_strength)
    if not np.isfinite(detail_strength) or not 0.0 <= detail_strength <= 2.0:
        raise ValueError(
            f"detail_strength must be in [0, 2], got {detail_strength}")
    lum = luminance(arr)
    base = _box_blur_2d(lum, int(radius))
    scaled_base = exposure * base
    compressed = scaled_base / (1.0 + scaled_base)
    detail = np.where(base > 0.0, lum / np.maximum(base, 1e-300), 1.0)
    mapped = compressed * detail ** detail_strength
    # Black pixels have no detail to restore.
    mapped = np.where(lum > 0.0, mapped, 0.0)
    return _apply_luminance(arr, lum, mapped)


def gamma_correct(image, gamma=2.2):
    """Apply display gamma to an LDR image in ``[0, 1]``: ``x ** (1/gamma)``."""
    arr = _validate_image(image, allow_above_one=False)
    gamma = _validate_positive(gamma, "gamma", high=10.0)
    return np.clip(arr, 0.0, 1.0) ** (1.0 / gamma)


def tone_map(image, method="reinhard", exposure=1.0, gamma=1.0,
             white_point=None, radius=8):
    """Tone-map ``image`` with the chosen operator, then optional gamma.

    ``method`` is one of ``"reinhard"``, ``"exponential"`` or
    ``"local"``.  ``white_point`` only applies to Reinhard and
    ``radius`` only to the local operator; passing them for another
    method is an error rather than silently ignored.
    """
    if method not in _METHODS:
        raise ValueError(
            f"method must be one of {_METHODS}, got {method!r}")
    if white_point is not None and method != "reinhard":
        raise ValueError("white_point only applies to method='reinhard'")
    if method == "reinhard":
        out = reinhard(image, exposure=exposure, white_point=white_point)
    elif method == "exponential":
        out = exponential(image, exposure=exposure)
    else:
        out = local_reinhard(image, exposure=exposure, radius=radius)
    gamma = _validate_positive(gamma, "gamma", high=10.0)
    if gamma != 1.0:
        out = gamma_correct(out, gamma=gamma)
    return out
