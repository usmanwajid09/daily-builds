"""Red-cyan anaglyph generation from a stereo pair.

The left view feeds the red channel, the right view the green/blue (cyan)
channels, so red/cyan glasses fuse them into a 3-D percept.  Four classic
channel-combination methods are provided:

- ``true``:       left red only, right green+blue only (dark, ghost-free).
- ``gray``:       luminance of left into red, luminance of right into cyan.
- ``half-color``: left red kept, cyan from right luminance (less retinal
  rivalry than true colour; the usual default).
- ``optimized``:  Dubois least-squares projection matrices, which minimise
  ghosting for typical red/cyan filters.

Images may be uint8 (0-255) or float in [0, 1]; the output matches the
input scale.  An optional horizontal ``disparity`` shift moves the right
view to set the zero-parallax plane.
"""
import numpy as np

METHODS = ("true", "gray", "half-color", "optimized")

# Dubois (2001) optimised anaglyph projection matrices.
_DUBOIS_LEFT = np.array([[0.437, 0.449, 0.164],
                         [-0.062, -0.062, -0.024],
                         [-0.048, -0.050, -0.017]])
_DUBOIS_RIGHT = np.array([[-0.011, -0.032, -0.007],
                          [0.377, 0.761, 0.009],
                          [-0.026, -0.093, 1.234]])

_LUMA = np.array([0.299, 0.587, 0.114])


def _validate_pair(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    for name, img in (("left", left), ("right", right)):
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"{name} must be HxWx3, got shape {img.shape}")
        if img.shape[0] < 1 or img.shape[1] < 1:
            raise ValueError(f"{name} image is empty")
        if not np.all(np.isfinite(img.astype(float))):
            raise ValueError(f"{name} contains non-finite values")
    if left.shape != right.shape:
        raise ValueError(f"left and right shapes differ: "
                         f"{left.shape} vs {right.shape}")
    return left, right


def luminance(image):
    """Rec. 601 luminance of an HxWx3 image, as float."""
    img = np.asarray(image, dtype=float)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"image must be HxWx3, got shape {img.shape}")
    return img @ _LUMA


def shift_image(image, dx):
    """Shift image content horizontally by ``dx`` pixels (positive = right).

    Vacated columns are filled by replicating the nearest edge column, so
    no black bars appear.  ``dx`` must be an integer with |dx| < width.
    """
    img = np.asarray(image)
    if img.ndim not in (2, 3):
        raise ValueError(f"image must be 2-D or 3-D, got shape {img.shape}")
    if not isinstance(dx, (int, np.integer)):
        raise ValueError("dx must be an integer number of pixels")
    if abs(dx) >= img.shape[1]:
        raise ValueError(f"|dx| must be < width ({img.shape[1]}), got {dx}")
    if dx == 0:
        return img.copy()
    out = np.empty_like(img)
    if dx > 0:
        out[:, dx:] = img[:, :-dx]
        out[:, :dx] = img[:, :1]
    else:
        out[:, :dx] = img[:, -dx:]
        out[:, dx:] = img[:, -1:]
    return out


def make_anaglyph(left, right, method="half-color", disparity=0):
    """Combine a stereo pair into a red-cyan anaglyph.

    ``disparity`` shifts the right view left by that many pixels (positive
    values push the scene behind the screen plane); negative values shift
    it right.  Returns uint8 for uint8 input, float in [0, 1] for float
    input in [0, 1].
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    left, right = _validate_pair(left, right)
    if not isinstance(disparity, (int, np.integer)):
        raise ValueError("disparity must be an integer number of pixels")
    float_input = np.issubdtype(left.dtype, np.floating)
    scale = 1.0 if float_input else 255.0
    l = left.astype(float) / scale
    r = right.astype(float) / scale
    if float_input and (l.min() < -1e-9 or l.max() > 1 + 1e-9
                        or r.min() < -1e-9 or r.max() > 1 + 1e-9):
        raise ValueError("float images must lie in [0, 1]")
    if disparity != 0:
        r = shift_image(r, -int(disparity))

    if method == "true":
        out = np.stack([l[..., 0], r[..., 1], r[..., 2]], axis=-1)
    elif method == "gray":
        out = np.stack([luminance(l), luminance(r), luminance(r)], axis=-1)
    elif method == "half-color":
        gray_r = luminance(r)
        out = np.stack([l[..., 0], gray_r, gray_r], axis=-1)
    else:  # optimized
        out = l @ _DUBOIS_LEFT.T + r @ _DUBOIS_RIGHT.T
    out = np.clip(out, 0.0, 1.0)
    if float_input:
        return out
    return np.round(out * 255).astype(np.uint8)
