"""Harris corner detector from scratch (numpy only).

For each pixel the structure tensor M = [[Sxx, Sxy], [Sxy, Syy]] is
built from Gaussian-smoothed squared/cross Sobel gradients. The Harris
response R = det(M) - k * trace(M)^2 is large and positive at corners,
negative on edges and ~0 in flat regions. Corners are local maxima of
R above a threshold, found by greedy non-maximum suppression.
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


def _check(name, value, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if lo is not None and value < lo:
        raise ValueError(f"{name} must be >= {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def _convolve(img, kernel):
    kh, kw = kernel.shape
    padded = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="edge")
    out = np.zeros_like(img)
    for i in range(kh):
        for j in range(kw):
            if kernel[i, j]:
                out += kernel[i, j] * padded[i:i + img.shape[0], j:j + img.shape[1]]
    return out


def _blur(img, sigma):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    k /= k.sum()
    return _convolve(_convolve(img, k[None, :]), k[:, None])


def structure_tensor(image, sigma=1.0):
    """Return (Sxx, Sxy, Syy): smoothed gradient second moments."""
    sigma = _check("sigma", sigma, lo=1e-9)
    img = _gray(image)
    gx, gy = _convolve(img, _SOBEL_X), _convolve(img, _SOBEL_Y)
    return _blur(gx * gx, sigma), _blur(gx * gy, sigma), _blur(gy * gy, sigma)


def harris_response(image, k=0.04, sigma=1.0):
    """Harris response map R = det(M) - k*trace(M)^2 (same HxW)."""
    k = _check("k", k, lo=0.0, hi=0.5)
    sxx, sxy, syy = structure_tensor(image, sigma)
    det = sxx * syy - sxy ** 2
    trace = sxx + syy
    return det - k * trace ** 2


def find_corners(response, threshold_ratio=0.01, min_distance=5, max_corners=None):
    """Greedy NMS on a response map.

    Returns a list of (y, x, response) sorted by descending response.
    A corner must exceed ``threshold_ratio * max(response)`` and be at
    least ``min_distance`` pixels (Chebyshev) from any stronger corner.
    """
    resp = np.asarray(response, dtype=np.float64)
    if resp.ndim != 2 or resp.size == 0:
        raise ValueError(f"response must be a non-empty 2D array, got shape {resp.shape}")
    if not np.all(np.isfinite(resp)):
        raise ValueError("response must contain only finite values")
    threshold_ratio = _check("threshold_ratio", threshold_ratio, lo=0.0, hi=1.0)
    if isinstance(min_distance, bool) or not isinstance(min_distance, (int, np.integer)) or min_distance < 1:
        raise ValueError(f"min_distance must be a positive integer, got {min_distance!r}")
    if max_corners is not None and (
            isinstance(max_corners, bool) or not isinstance(max_corners, (int, np.integer)) or max_corners < 1):
        raise ValueError(f"max_corners must be a positive integer or None, got {max_corners!r}")
    peak = resp.max()
    if peak <= 0:
        return []
    ys, xs = np.nonzero(resp > threshold_ratio * peak)
    order = np.argsort(-resp[ys, xs])
    corners, taken = [], np.zeros(resp.shape, dtype=bool)
    h, w = resp.shape
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        if taken[y, x]:
            continue
        corners.append((y, x, float(resp[y, x])))
        if max_corners is not None and len(corners) >= max_corners:
            break
        y0, y1 = max(0, y - min_distance + 1), min(h, y + min_distance)
        x0, x1 = max(0, x - min_distance + 1), min(w, x + min_distance)
        taken[y0:y1, x0:x1] = True
    return corners


class HarrisCornerDetector:
    """Reusable detector; see module docstring for the maths."""

    def __init__(self, k=0.04, sigma=1.0, threshold_ratio=0.01, min_distance=5):
        self.k = _check("k", k, lo=0.0, hi=0.5)
        self.sigma = _check("sigma", sigma, lo=1e-9)
        self.threshold_ratio = _check("threshold_ratio", threshold_ratio, lo=0.0, hi=1.0)
        if isinstance(min_distance, bool) or not isinstance(min_distance, (int, np.integer)) or min_distance < 1:
            raise ValueError(f"min_distance must be a positive integer, got {min_distance!r}")
        self.min_distance = int(min_distance)

    def response(self, image):
        return harris_response(image, k=self.k, sigma=self.sigma)

    def detect(self, image, max_corners=None):
        """Return [(y, x, response), ...] strongest first."""
        return find_corners(self.response(image), self.threshold_ratio,
                            self.min_distance, max_corners)

    __call__ = detect


def detect_corners(image, k=0.04, sigma=1.0, threshold_ratio=0.01, min_distance=5, max_corners=None):
    """One-shot convenience wrapper around :class:`HarrisCornerDetector`."""
    return HarrisCornerDetector(k, sigma, threshold_ratio, min_distance).detect(image, max_corners)
