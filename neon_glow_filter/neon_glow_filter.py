"""Neon glow filter for images (numpy only, from scratch).

Pipeline:

1. Sobel gradients on the grayscale image give an edge-strength mask
   (a clean black-to-white step scores 1.0 after dividing by 4, the
   Sobel kernel's positive weight sum).
2. The mask is blurred with a separable Gaussian (built from scratch,
   truncated at 3 sigma) -- that soft halo is the glow.
3. The glow, tinted with a neon colour, is added over the original
   image darkened by ``background_dim``, so the sign-tube edges pop
   against a dimmed backdrop.

Input is HxWx3 RGB or HxW grayscale, float in [0, 1] (uint8 in
[0, 255] is also accepted).  Output is always HxWx3, mirroring the
input kind: float in [0, 1] out for float in, uint8 out for uint8 in.
"""

import numpy as np

__all__ = [
    "NEON_COLOURS", "apply_neon_glow", "edge_magnitude",
    "gaussian_kernel", "gaussian_blur", "make_test_image", "to_grayscale",
]

NEON_COLOURS = {
    "cyan": (0.0, 1.0, 1.0),
    "magenta": (1.0, 0.0, 1.0),
    "pink": (1.0, 0.2, 0.6),
    "lime": (0.4, 1.0, 0.0),
    "orange": (1.0, 0.5, 0.0),
    "violet": (0.6, 0.2, 1.0),
    "blue": (0.2, 0.4, 1.0),
    "yellow": (1.0, 1.0, 0.0),
}

_LUMINANCE_WEIGHTS = np.array([0.299, 0.587, 0.114])
_SOBEL_X = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
_SOBEL_Y = _SOBEL_X.T.copy()


def _validate_image(image):
    """Return ``(rgb_float_in_[0,1], was_uint8)`` or raise ValueError."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 3:
        rgb = True
    elif arr.ndim == 2:
        rgb = False
    else:
        raise ValueError(
            f"expected an HxW grayscale or HxWx3 RGB image, "
            f"got shape {arr.shape}")
    if arr.size == 0 or min(arr.shape[:2]) < 3:
        raise ValueError(f"image must be at least 3x3, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float64) / 255.0
        was_uint8 = True
    elif np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
        was_uint8 = False
        if not np.all(np.isfinite(arr)):
            raise ValueError("image contains non-finite values (NaN or inf)")
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError(
                f"float image values must lie in [0, 1], got range "
                f"[{arr.min():.4g}, {arr.max():.4g}]")
    else:
        raise ValueError(
            f"image dtype {arr.dtype} is not supported; "
            "use uint8 in [0, 255] or float in [0, 1]")
    if not rgb:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    return np.clip(arr, 0.0, 1.0), was_uint8


def _validate_number(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)) \
            or not np.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a number in [{low}, {high}], "
                         f"got {value!r}")
    return float(value)


def _validate_colour(colour):
    if isinstance(colour, str):
        if colour.lower() not in NEON_COLOURS:
            raise ValueError(
                f"unknown neon colour {colour!r}; choose from "
                f"{sorted(NEON_COLOURS)} or pass an (r, g, b) tuple")
        return np.array(NEON_COLOURS[colour.lower()], dtype=np.float64)
    try:
        rgb = np.asarray(colour, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"colour must be a name or (r, g, b) tuple, "
                         f"got {colour!r}") from None
    if rgb.shape != (3,) or not np.all(np.isfinite(rgb)) \
            or rgb.min() < 0.0 or rgb.max() > 1.0:
        raise ValueError(f"colour tuple must be 3 values in [0, 1], "
                         f"got {colour!r}")
    return rgb


def to_grayscale(image):
    """Luminance (0.299/0.587/0.114) of an image, float in [0, 1]."""
    rgb, _ = _validate_image(image)
    return rgb @ _LUMINANCE_WEIGHTS


def _convolve3x3(gray, kernel):
    padded = np.pad(gray, 1, mode="edge")
    out = np.zeros_like(gray)
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * padded[dy:dy + gray.shape[0],
                                            dx:dx + gray.shape[1]]
    return out


def edge_magnitude(image):
    """Sobel edge strength in [0, 1]; a full black/white step is 1.0."""
    gray = to_grayscale(image)
    gx = _convolve3x3(gray, _SOBEL_X) / 4.0
    gy = _convolve3x3(gray, _SOBEL_Y) / 4.0
    return np.clip(np.hypot(gx, gy), 0.0, 1.0)


def gaussian_kernel(sigma):
    """Normalised 1-D Gaussian kernel truncated at 3 sigma."""
    sigma = _validate_number("sigma", sigma, 0.1, 50.0)
    radius = max(1, int(np.ceil(3.0 * sigma)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(xs ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def _blur_axis(arr, kernel, axis):
    radius = len(kernel) // 2
    pad = [(0, 0)] * arr.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(arr, pad, mode="edge")
    out = np.zeros_like(arr)
    for i, weight in enumerate(kernel):
        window = [slice(None)] * arr.ndim
        window[axis] = slice(i, i + arr.shape[axis])
        out += weight * padded[tuple(window)]
    return out


def gaussian_blur(image, sigma=2.0):
    """Separable Gaussian blur of a 2-D float array (edge padding)."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"expected a non-empty 2-D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("array contains non-finite values (NaN or inf)")
    kernel = gaussian_kernel(sigma)
    return _blur_axis(_blur_axis(arr, kernel, axis=1), kernel, axis=0)


def apply_neon_glow(image, colour="cyan", sigma=2.0, glow_radius=None,
                    intensity=1.0, background_dim=0.35):
    """Add a neon glow along the image's edges.

    ``colour`` is a name from :data:`NEON_COLOURS` or an (r, g, b)
    tuple in [0, 1].  ``sigma`` sets the glow spread; ``glow_radius``
    (halo radius in pixels) may be given instead, as sigma = radius/3
    since the kernel truncates at 3 sigma.  ``intensity`` scales the
    glow brightness and ``background_dim`` is the fraction of the
    original image kept underneath (0 = black backdrop, 1 = untouched).
    """
    rgb, was_uint8 = _validate_image(image)
    tint = _validate_colour(colour)
    if glow_radius is not None:
        if sigma != 2.0:
            raise ValueError("pass either sigma or glow_radius, not both")
        sigma = _validate_number("glow_radius", glow_radius, 0.3, 150.0) / 3.0
    sigma = _validate_number("sigma", sigma, 0.1, 50.0)
    intensity = _validate_number("intensity", intensity, 0.0, 10.0)
    background_dim = _validate_number("background_dim", background_dim, 0.0, 1.0)

    glow = gaussian_blur(edge_magnitude(rgb), sigma)
    out = rgb * background_dim + intensity * glow[:, :, None] * tint
    out = np.clip(out, 0.0, 1.0)
    if was_uint8:
        return np.round(out * 255.0).astype(np.uint8)
    return out


def make_test_image(height=64, width=64):
    """Deterministic synthetic RGB image: colour gradients + a disc."""
    for name, value in (("height", height), ("width", width)):
        if not isinstance(value, (int, np.integer)) \
                or isinstance(value, bool) or value < 8:
            raise ValueError(f"{name} must be an integer >= 8, got {value!r}")
    xs = np.linspace(0.0, 1.0, width)
    ys = np.linspace(0.0, 1.0, height)
    red = np.tile(xs, (height, 1))
    green = np.tile(ys[:, None], (1, width))
    blue = 0.5 * (red + green)
    image = np.stack([red, green, blue], axis=2)
    yy, xx = np.mgrid[0:height, 0:width]
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= (min(height, width) / 4.0) ** 2
    image[disc] = (0.1, 0.1, 0.1)
    return image
