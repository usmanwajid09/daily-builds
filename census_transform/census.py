"""Census transform and stereo matching, from scratch (numpy only).

The census transform (Zabih & Woodfill, 1994) encodes each pixel's
neighbourhood as a bit string: bit ``k`` is 1 when neighbour ``k`` is
darker than the centre pixel.  Because only *relative* order is kept,
the encoding is invariant to any monotonic brightness change (gain,
offset, gamma), which makes it a robust matching cost for stereo
disparity and template matching via Hamming distance.

Images are 2D grayscale numpy arrays, float in ``[0, 1]`` or ``uint8``
in ``[0, 255]`` (either works; only comparisons are used).  The census
map has the same shape as the image: borders use replicate padding.
Windows are odd ``(height, width)`` pairs with at most 64 neighbours
(e.g. up to 7x9), so each code fits in a uint64.  Bit order is
row-major over the window, skipping the centre; the first neighbour
is the most significant bit.
"""

import numpy as np

_MAX_BITS = 64


def _validate_image(image, name="image"):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _validate_window(window):
    if isinstance(window, (int, np.integer)) and not isinstance(window, bool):
        window = (int(window), int(window))
    try:
        height, width = window
    except (TypeError, ValueError):
        raise ValueError(
            f"window must be an int or (height, width) pair, got {window!r}") from None
    for value, name in ((height, "window height"), (width, "window width")):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an odd positive integer, got {value!r}")
        if int(value) < 1 or int(value) % 2 == 0:
            raise ValueError(f"{name} must be an odd positive integer, got {value}")
    height, width = int(height), int(width)
    if height * width - 1 > _MAX_BITS:
        raise ValueError(
            f"window {height}x{width} has {height * width - 1} neighbours; "
            f"at most {_MAX_BITS} fit in a uint64 code")
    if height * width < 3:
        raise ValueError("window must contain at least 2 neighbours (e.g. 1x3 or 3x3)")
    return height, width


def census_transform(image, window=(3, 3)):
    """Return the census code of every pixel as a uint64 array.

    For each pixel, neighbours are visited row-major (skipping the
    centre); a bit is 1 when that neighbour is strictly darker than
    the centre.  A flat neighbourhood therefore gives code 0.  The
    output has the same shape as ``image`` (replicate padding).
    """
    arr = _validate_image(image)
    win_h, win_w = _validate_window(window)
    pad_h, pad_w = win_h // 2, win_w // 2
    padded = np.pad(arr, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")
    height, width = arr.shape
    codes = np.zeros((height, width), dtype=np.uint64)
    for i in range(win_h):
        for j in range(win_w):
            if i == pad_h and j == pad_w:
                continue
            neighbour = padded[i:i + height, j:j + width]
            codes = (codes << np.uint64(1)) | (neighbour < arr).astype(np.uint64)
    return codes


def hamming_distance(a, b):
    """Return Hamming distance(s) between census codes.

    ``a`` and ``b`` may be scalars or equal-shaped (broadcastable)
    integer arrays; the result is an int for scalar input, otherwise
    an int array of popcounts of ``a XOR b``.
    """
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    for arr, name in ((a_arr, "a"), (b_arr, "b")):
        if arr.dtype.kind not in "iu":
            raise ValueError(f"{name} must contain integer codes, got dtype {arr.dtype}")
        if arr.dtype.kind == "i" and arr.size and (arr < 0).any():
            raise ValueError(f"{name} must contain non-negative codes")
    try:
        xor = np.bitwise_xor(a_arr.astype(np.uint64), b_arr.astype(np.uint64))
    except ValueError:
        raise ValueError(
            f"a and b shapes {a_arr.shape} and {b_arr.shape} are not broadcastable") from None
    # np.bitwise_count exists in numpy >= 2.0; fall back to a byte table.
    if hasattr(np, "bitwise_count"):
        dist = np.bitwise_count(xor).astype(np.int64)
    else:  # pragma: no cover - exercised only on old numpy
        table = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
        dist = table[xor.view(np.uint8).reshape(xor.shape + (8,))].sum(axis=-1)
    return int(dist) if dist.ndim == 0 else dist


def census_cost_volume(left, right, max_disparity, window=(5, 5)):
    """Return stereo matching costs of shape ``(H, W, max_disparity+1)``.

    ``cost[row, col, d]`` is the Hamming distance between the census
    code at ``left[row, col]`` and at ``right[row, col - d]`` (the
    standard rectified-stereo convention: a point appears shifted
    left in the right image).  Columns where ``col - d < 0`` get
    ``np.inf``.  Both images must have the same shape.
    """
    left_arr = _validate_image(left, "left")
    right_arr = _validate_image(right, "right")
    if left_arr.shape != right_arr.shape:
        raise ValueError(
            f"left and right must have equal shapes, got "
            f"{left_arr.shape} and {right_arr.shape}")
    if isinstance(max_disparity, bool) or not isinstance(
            max_disparity, (int, np.integer)):
        raise ValueError(f"max_disparity must be a non-negative integer, got {max_disparity!r}")
    max_disparity = int(max_disparity)
    if max_disparity < 0:
        raise ValueError(f"max_disparity must be a non-negative integer, got {max_disparity}")
    if max_disparity >= left_arr.shape[1]:
        raise ValueError(
            f"max_disparity ({max_disparity}) must be smaller than image "
            f"width ({left_arr.shape[1]})")
    left_codes = census_transform(left_arr, window)
    right_codes = census_transform(right_arr, window)
    height, width = left_arr.shape
    volume = np.full((height, width, max_disparity + 1), np.inf)
    for d in range(max_disparity + 1):
        dist = hamming_distance(left_codes[:, d:], right_codes[:, :width - d])
        volume[:, d:, d] = dist
    return volume


def compute_disparity(left, right, max_disparity, window=(5, 5)):
    """Return the winner-take-all disparity map as an int array.

    Each pixel's disparity is the ``d`` minimising the census Hamming
    cost (ties go to the smallest ``d``).  Larger disparity means a
    closer surface.  No spatial regularisation is applied, so expect
    noise in flat/textureless regions.
    """
    volume = census_cost_volume(left, right, max_disparity, window)
    return np.argmin(volume, axis=2).astype(np.int64)
