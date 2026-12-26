"""Canny edge detector from scratch (numpy only).

Pipeline: Gaussian smoothing -> Sobel gradients -> non-maximum
suppression along the gradient direction -> double threshold ->
hysteresis (weak edges kept only when 8-connected to a strong edge).
Replicate padding is used so flat borders do not invent edges.
"""
import numpy as np

_SOBEL_X = np.array([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
_SOBEL_Y = _SOBEL_X.T.copy()
_LUM = np.array([0.299, 0.587, 0.114])


def _gray(image):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    arr = arr.astype(np.float64)
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = arr @ _LUM
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim != 2:
        raise ValueError(f"image must be 2D or HxWx3, got shape {arr.shape}")
    if arr.size == 0 or min(arr.shape) < 3:
        raise ValueError(f"image must be at least 3x3, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def _check_number(name, value, *, positive=False, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if positive and value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def gaussian_kernel(sigma):
    """Normalised 1D Gaussian kernel covering +/-3 sigma."""
    sigma = _check_number("sigma", sigma, positive=True)
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _convolve(img, kernel):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img, ((ph, ph), (pw, pw)), mode="edge")
    out = np.zeros_like(img)
    for i in range(kh):
        for j in range(kw):
            if kernel[i, j]:
                out += kernel[i, j] * padded[i:i + img.shape[0], j:j + img.shape[1]]
    return out


def gaussian_blur(image, sigma=1.0):
    """Separable Gaussian blur of a grayscale/RGB image."""
    img = _gray(image)
    k = gaussian_kernel(sigma)
    return _convolve(_convolve(img, k[None, :]), k[:, None])


def sobel_gradients(image):
    """Return (gx, gy, magnitude, angle_degrees in [0,180))."""
    img = _gray(image)
    gx, gy = _convolve(img, _SOBEL_X), _convolve(img, _SOBEL_Y)
    mag = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    return gx, gy, mag, angle


def non_maximum_suppression(magnitude, angle):
    """Thin magnitude: keep a pixel only if it is the local max along
    its quantised gradient direction (0/45/90/135 degrees)."""
    mag = np.asarray(magnitude, dtype=np.float64)
    ang = np.asarray(angle, dtype=np.float64)
    if mag.ndim != 2 or ang.shape != mag.shape:
        raise ValueError(f"magnitude and angle must be same-shape 2D arrays, got {mag.shape} and {ang.shape}")
    if mag.size == 0 or not np.all(np.isfinite(mag)) or not np.all(np.isfinite(ang)):
        raise ValueError("magnitude and angle must be non-empty and finite")
    if np.any(mag < 0):
        raise ValueError("magnitude must be >= 0")
    sector = ((ang % 180.0 + 22.5) // 45).astype(int) % 4
    padded = np.pad(mag, 1, mode="constant")
    neighbours = {
        0: (padded[1:-1, :-2], padded[1:-1, 2:]),      # gradient E-W
        1: (padded[:-2, 2:], padded[2:, :-2]),          # NE-SW
        2: (padded[:-2, 1:-1], padded[2:, 1:-1]),       # N-S
        3: (padded[:-2, :-2], padded[2:, 2:]),          # NW-SE
    }
    out = np.zeros_like(mag)
    for s, (a, b) in neighbours.items():
        keep = (sector == s) & (mag >= a) & (mag >= b)
        out[keep] = mag[keep]
    out[[0, -1], :] = 0
    out[:, [0, -1]] = 0
    return out


def hysteresis(thinned, low, high):
    """Boolean edge map: strong (>=high) plus weak ([low,high)) pixels
    8-connected to a strong pixel through other weak pixels."""
    mag = np.asarray(thinned, dtype=np.float64)
    if mag.ndim != 2 or mag.size == 0:
        raise ValueError(f"thinned must be a non-empty 2D array, got shape {mag.shape}")
    low = _check_number("low_threshold", low, nonnegative=True)
    high = _check_number("high_threshold", high, nonnegative=True)
    if low > high:
        raise ValueError(f"low_threshold ({low}) must be <= high_threshold ({high})")
    strong = mag >= high
    weak = (mag >= low) & ~strong
    edges = strong.copy()
    stack = [tuple(p) for p in np.argwhere(strong)]
    h, w = mag.shape
    while stack:
        y, x = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and weak[ny, nx] and not edges[ny, nx]:
                    edges[ny, nx] = True
                    stack.append((ny, nx))
    return edges


class CannyEdgeDetector:
    """Reusable detector. Thresholds are on Sobel magnitude (a full
    0->255 step gives magnitude ~1020 before smoothing)."""

    def __init__(self, sigma=1.0, low_threshold=50.0, high_threshold=150.0):
        self.sigma = _check_number("sigma", sigma, positive=True)
        self.low_threshold = _check_number("low_threshold", low_threshold, nonnegative=True)
        self.high_threshold = _check_number("high_threshold", high_threshold, nonnegative=True)
        if self.low_threshold > self.high_threshold:
            raise ValueError(f"low_threshold ({self.low_threshold}) must be <= high_threshold ({self.high_threshold})")

    def detect(self, image):
        """Return boolean edge map, same HxW as the input."""
        blurred = gaussian_blur(image, self.sigma)
        _, _, mag, angle = sobel_gradients(blurred)
        return hysteresis(non_maximum_suppression(mag, angle),
                          self.low_threshold, self.high_threshold)

    __call__ = detect


def detect_edges(image, sigma=1.0, low_threshold=50.0, high_threshold=150.0):
    """One-shot convenience wrapper around :class:`CannyEdgeDetector`."""
    return CannyEdgeDetector(sigma, low_threshold, high_threshold).detect(image)
