"""SURF-style features from scratch (numpy only).

A compact, faithful-in-spirit SURF pipeline:
1. Integral image, so any axis-aligned box sum is O(1).
2. Blob detection: the Hessian determinant is approximated with box
   filters (Dxx, Dyy, Dxy) at several filter sizes (scales); keypoints
   are 3D (x, y, scale) local maxima of det(H) ~= Dxx*Dyy - (0.9*Dxy)^2.
3. Orientation from Haar-wavelet responses in a circular neighbourhood.
4. 64-D descriptor: Haar responses summed over a 4x4 grid of subregions
   (sum dx, sum |dx|, sum dy, sum |dy| each), L2-normalised.
"""
import numpy as np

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
    if arr.size == 0 or min(arr.shape) < 9:
        raise ValueError(f"image must be at least 9x9, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    return arr


def integral_image(image):
    """Padded integral image: ii[y+1, x+1] = sum of pixels rows<=y, cols<=x."""
    img = _gray(image)
    return np.pad(img.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))


def box_sum(ii, y0, x0, y1, x1):
    """Sum over rows [y0, y1), cols [x0, x1) of the original image.

    Coordinates are clipped to the image; an empty box sums to 0.
    """
    ii = np.asarray(ii, dtype=np.float64)
    if ii.ndim != 2 or min(ii.shape) < 2:
        raise ValueError(f"ii must be a padded integral image, got shape {ii.shape}")
    for name, v in (("y0", y0), ("x0", x0), ("y1", y1), ("x1", x1)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} must be an integer, got {v!r}")
    h, w = ii.shape[0] - 1, ii.shape[1] - 1
    y0, y1 = min(max(int(y0), 0), h), min(max(int(y1), 0), h)
    x0, x1 = min(max(int(x0), 0), w), min(max(int(x1), 0), w)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    return float(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])


def _box_map(ii, y0, x0, y1, x1):
    """Vectorised box sums for arrays of corners (already in-bounds)."""
    return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]


def hessian_response(image, filter_size=9):
    """Approximate Hessian determinant map for one box-filter scale.

    filter_size must be a multiple of 3, >= 9 (9, 15, 21, ... as in
    SURF). Response is normalised by filter area so scales compare.
    Borders within filter_size//2 of the edge are 0.
    """
    if isinstance(filter_size, bool) or not isinstance(filter_size, (int, np.integer)) \
            or filter_size < 9 or filter_size % 3 != 0:
        raise ValueError(f"filter_size must be a multiple of 3 and >= 9, got {filter_size!r}")
    img = _gray(image)
    f = int(filter_size)
    lobe = f // 3
    half = f // 2
    ii = integral_image(img)
    h, w = img.shape
    resp = np.zeros((h, w))
    if h <= f or w <= f:
        return resp
    ys, xs = np.mgrid[half:h - half, half:w - half]
    # Dxx: three vertical lobes (+1, -2, +1) spanning the filter height
    def lobe_sum(dy0, dy1, dx0, dx1):
        return _box_map(ii, ys + dy0, xs + dx0, ys + dy1, xs + dx1)
    dxx = (lobe_sum(-half, half + 1, -half, -half + lobe)
           - 2 * lobe_sum(-half, half + 1, -half + lobe, half + 1 - lobe)
           + lobe_sum(-half, half + 1, half + 1 - lobe, half + 1))
    dyy = (lobe_sum(-half, -half + lobe, -half, half + 1)
           - 2 * lobe_sum(-half + lobe, half + 1 - lobe, -half, half + 1)
           + lobe_sum(half + 1 - lobe, half + 1, -half, half + 1))
    # Dxy: four quadrants (+1, -1; -1, +1) of lobe x lobe around centre
    dxy = (lobe_sum(-lobe, 0, -lobe, 0) - lobe_sum(-lobe, 0, 1, lobe + 1)
           - lobe_sum(1, lobe + 1, -lobe, 0) + lobe_sum(1, lobe + 1, 1, lobe + 1))
    norm = float(f * f)
    resp[half:h - half, half:w - half] = (dxx * dyy - (0.9 * dxy) ** 2) / (norm ** 2)
    return resp


def detect_keypoints(image, threshold=100.0, filter_sizes=(9, 15, 21, 27), max_keypoints=None):
    """Detect blob keypoints across scales.

    Returns [(y, x, scale, response), ...] strongest first, where
    scale = filter_size * 1.2 / 9 (SURF's sigma for that filter).
    A keypoint is a strict 3x3x3 maximum over (y, x, scale).
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)) \
            or not np.isfinite(threshold) or threshold < 0:
        raise ValueError(f"threshold must be a finite number >= 0, got {threshold!r}")
    try:
        sizes = tuple(filter_sizes)
    except TypeError:
        raise ValueError(f"filter_sizes must be an iterable of ints, got {filter_sizes!r}") from None
    if not sizes:
        raise ValueError("filter_sizes must be non-empty")
    if max_keypoints is not None and (
            isinstance(max_keypoints, bool) or not isinstance(max_keypoints, (int, np.integer))
            or max_keypoints < 1):
        raise ValueError(f"max_keypoints must be a positive integer or None, got {max_keypoints!r}")
    img = _gray(image)
    stack = np.stack([hessian_response(img, f) for f in sizes])  # validates sizes
    keypoints = []
    padded = np.pad(stack, ((1, 1), (1, 1), (1, 1)), constant_values=-np.inf)
    for s in range(len(sizes)):
        centre = padded[s + 1, 1:-1, 1:-1]
        is_max = centre > threshold
        for ds in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if ds == dy == dx == 0:
                        continue
                    is_max &= centre >= padded[s + 1 + ds, 1 + dy:1 + dy + centre.shape[0],
                                               1 + dx:1 + dx + centre.shape[1]]
        ys, xs = np.nonzero(is_max)
        scale = sizes[s] * 1.2 / 9.0
        keypoints += [(int(y), int(x), float(scale), float(centre[y, x])) for y, x in zip(ys, xs)]
    keypoints.sort(key=lambda kp: -kp[3])
    return keypoints[:max_keypoints] if max_keypoints else keypoints


def _haar(ii, y, x, half):
    """Haar responses (dx, dy) at (y, x) with wavelet half-size ``half``."""
    dx = box_sum(ii, y - half, x, y + half, x + half) - box_sum(ii, y - half, x - half, y + half, x)
    dy = box_sum(ii, y, x - half, y + half, x + half) - box_sum(ii, y - half, x - half, y, x + half)
    return dx, dy


def assign_orientation(image, y, x, scale):
    """Dominant gradient orientation (radians, [-pi, pi]) at a keypoint."""
    img = _gray(image)
    if isinstance(scale, bool) or not isinstance(scale, (int, float, np.floating)) \
            or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be a positive number, got {scale!r}")
    h, w = img.shape
    if not (0 <= y < h and 0 <= x < w):
        raise ValueError(f"keypoint (y={y}, x={x}) is outside image shape {img.shape}")
    ii = integral_image(img)
    radius = max(1, int(round(6 * scale)))
    half = max(1, int(round(scale)))
    angles, weights = [], []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            hx, hy = _haar(ii, y + dy, x + dx, half)
            angles.append(np.arctan2(hy, hx))
            weights.append(np.hypot(hx, hy) * np.exp(-(dx * dx + dy * dy) / (2 * (2.5 * scale) ** 2)))
    angles, weights = np.array(angles), np.array(weights)
    if weights.sum() == 0:
        return 0.0
    # Sliding pi/3 window with the largest summed response vector.
    best_angle, best_mag = 0.0, -1.0
    for start in np.arange(-np.pi, np.pi, np.pi / 18):
        diff = (angles - start) % (2 * np.pi)
        sel = diff < np.pi / 3
        if not sel.any():
            continue
        vx = (weights[sel] * np.cos(angles[sel])).sum()
        vy = (weights[sel] * np.sin(angles[sel])).sum()
        if np.hypot(vx, vy) > best_mag:
            best_mag, best_angle = np.hypot(vx, vy), float(np.arctan2(vy, vx))
    return best_angle


def describe(image, y, x, scale, orientation=None):
    """64-D L2-normalised SURF descriptor at a keypoint.

    Samples Haar responses on a 20x20 grid (spacing = scale) rotated by
    ``orientation`` (assigned automatically when None), pooled over a
    4x4 grid of subregions.
    """
    img = _gray(image)
    if isinstance(scale, bool) or not isinstance(scale, (int, float, np.floating)) \
            or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be a positive number, got {scale!r}")
    h, w = img.shape
    if not (0 <= y < h and 0 <= x < w):
        raise ValueError(f"keypoint (y={y}, x={x}) is outside image shape {img.shape}")
    if orientation is None:
        orientation = assign_orientation(img, y, x, scale)
    if isinstance(orientation, bool) or not isinstance(orientation, (int, float, np.floating)) \
            or not np.isfinite(orientation):
        raise ValueError(f"orientation must be a finite number, got {orientation!r}")
    ii = integral_image(img)
    half = max(1, int(round(scale)))
    cos_o, sin_o = np.cos(orientation), np.sin(orientation)
    desc = np.zeros(64)
    for i in range(-10, 10):
        for j in range(-10, 10):
            # Sample point in the rotated frame, Gaussian-weighted.
            sx = int(round(x + (j * cos_o - i * sin_o) * scale))
            sy = int(round(y + (j * sin_o + i * cos_o) * scale))
            hx, hy = _haar(ii, sy, sx, half)
            dx = hx * cos_o + hy * sin_o    # rotate response into keypoint frame
            dy = -hx * sin_o + hy * cos_o
            weight = np.exp(-(i * i + j * j) / (2 * 3.3 ** 2))
            cell = ((i + 10) // 5) * 4 + (j + 10) // 5
            desc[cell * 4:cell * 4 + 4] += weight * np.array([dx, abs(dx), dy, abs(dy)])
    norm = np.linalg.norm(desc)
    return desc / norm if norm > 0 else desc


def extract_features(image, threshold=100.0, max_keypoints=None):
    """Full pipeline: returns (keypoints, descriptors Nx64).

    Each keypoint is (y, x, scale, response, orientation).
    """
    img = _gray(image)
    raw = detect_keypoints(img, threshold=threshold, max_keypoints=max_keypoints)
    keypoints, descriptors = [], []
    for y, x, scale, resp in raw:
        ori = assign_orientation(img, y, x, scale)
        keypoints.append((y, x, scale, resp, ori))
        descriptors.append(describe(img, y, x, scale, ori))
    desc = np.array(descriptors) if descriptors else np.zeros((0, 64))
    return keypoints, desc
