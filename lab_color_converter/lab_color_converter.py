"""sRGB <-> CIE L*a*b* conversion (via CIE XYZ, D65), from scratch.

Images are float arrays of shape ``(H, W, 3)``.  sRGB channels lie in
``[0, 1]``.  In L*a*b*, L* (lightness) lies in ``[0, 100]`` and a*/b*
(green-red / blue-yellow opponent axes) are roughly in ``[-128, 127]``
for real surface colours.

Also provides ``delta_e_cie76``: the Euclidean distance between two
L*a*b* colours, the classic perceptual colour-difference measure
(values around 1 are barely noticeable; above ~5 is clearly different).
"""

import numpy as np

D65_WHITE = np.array([0.95047, 1.00000, 1.08883])
_DELTA = 6.0 / 29.0

_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_XYZ_TO_RGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ]
)


def _validate_image(image, name):
    try:
        arr = np.asarray(image, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array of shape (H, W, 3)") from exc
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{name} must have shape (H, W, 3), got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_srgb(image, name="image"):
    arr = _validate_image(image, name)
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} sRGB values must lie in [0, 1]")
    return arr


def _validate_lab(lab, name="lab"):
    arr = _validate_image(lab, name)
    if np.any(arr[..., 0] < 0.0) or np.any(arr[..., 0] > 100.0):
        raise ValueError(f"{name} L* values must lie in [0, 100]")
    if np.any(np.abs(arr[..., 1:]) > 200.0):
        raise ValueError(f"{name} a*/b* values must lie in [-200, 200]")
    return arr


def _srgb_to_xyz(srgb):
    linear = np.where(
        srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4
    )
    return linear @ _RGB_TO_XYZ.T


def _xyz_to_srgb(xyz):
    linear = xyz @ _XYZ_TO_RGB.T
    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.sign(linear) * np.abs(linear) ** (1.0 / 2.4) - 0.055,
    )
    return np.clip(srgb, 0.0, 1.0)


def _f(t):
    return np.where(t > _DELTA**3, np.cbrt(t), t / (3.0 * _DELTA**2) + 4.0 / 29.0)


def _f_inverse(t):
    return np.where(t > _DELTA, t**3, 3.0 * _DELTA**2 * (t - 4.0 / 29.0))


def srgb_to_lab(image):
    """Convert an sRGB image in [0, 1] to CIE L*a*b* (D65)."""
    xyz = _srgb_to_xyz(_validate_srgb(image))
    fx, fy, fz = (_f(xyz[..., i] / D65_WHITE[i]) for i in range(3))
    lightness = 116.0 * fy - 16.0
    a_axis = 500.0 * (fx - fy)
    b_axis = 200.0 * (fy - fz)
    return np.stack([lightness, a_axis, b_axis], axis=2)


def lab_to_srgb(lab):
    """Convert CIE L*a*b* (D65) back to sRGB in [0, 1], clipping out-of-gamut."""
    arr = _validate_lab(lab)
    fy = (arr[..., 0] + 16.0) / 116.0
    fx = fy + arr[..., 1] / 500.0
    fz = fy - arr[..., 2] / 200.0
    xyz = np.stack(
        [
            _f_inverse(fx) * D65_WHITE[0],
            _f_inverse(fy) * D65_WHITE[1],
            _f_inverse(fz) * D65_WHITE[2],
        ],
        axis=2,
    )
    # L* = 0 is exactly black; guard the linear segment's tiny residue.
    xyz = np.where(arr[..., :1] == 0.0, 0.0, xyz)
    return _xyz_to_srgb(xyz)


def delta_e_cie76(lab_a, lab_b):
    """CIE76 colour difference between two L*a*b* images.

    Returns an ``(H, W)`` array of Euclidean distances in L*a*b* space.
    """
    a = _validate_lab(lab_a, "lab_a")
    b = _validate_lab(lab_b, "lab_b")
    if a.shape != b.shape:
        raise ValueError(f"lab_a and lab_b must have the same shape, got {a.shape} and {b.shape}")
    return np.sqrt(np.sum((a - b) ** 2, axis=2))


# Short alias, matching the common name for the measure.
delta_e = delta_e_cie76
