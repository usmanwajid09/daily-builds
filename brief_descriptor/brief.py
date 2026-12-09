"""BRIEF binary descriptors, from scratch (numpy only).

BRIEF (Calonder et al., 2010) describes a patch around a keypoint by a
string of intensity comparisons: for ``n_bits`` fixed pairs of sample
points ``(p, q)`` inside the patch, bit ``i`` is 1 when the (smoothed)
intensity at ``p`` is less than at ``q``.  Descriptors are compared by
Hamming distance, which makes matching fast and, because only relative
order matters, robust to monotonic brightness changes.

Images are 2D grayscale numpy arrays, float in ``[0, 1]`` or ``uint8``
in ``[0, 255]`` (only relative order is used, so either works).
Keypoints are ``(row, col)`` integer pairs and must lie at least
``patch_size // 2`` pixels from every border; use
:func:`filter_valid_keypoints` to drop ones that do not.
"""

import numpy as np


def _validate_image(image):
    arr = np.asarray(image)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"image must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("image must contain only finite values")
    return arr


def _validate_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    value = int(value)
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _validate_patch_size(patch_size):
    patch_size = _validate_positive_int(patch_size, "patch_size")
    if patch_size % 2 == 0 or patch_size < 3:
        raise ValueError(f"patch_size must be odd and >= 3, got {patch_size}")
    return patch_size


def generate_sampling_pattern(n_bits=256, patch_size=31, seed=0):
    """Return a BRIEF sampling pattern of shape ``(n_bits, 2, 2)``.

    ``pattern[i] = ((dr1, dc1), (dr2, dc2))`` are the offsets of the
    two points compared for bit ``i``, drawn from a Gaussian centred
    on the keypoint (the paper's best-performing distribution) and
    clipped to the patch.  The same ``seed`` always gives the same
    pattern, which is essential: descriptors are only comparable when
    built with the same pattern.
    """
    n_bits = _validate_positive_int(n_bits, "n_bits")
    patch_size = _validate_patch_size(patch_size)
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    radius = patch_size // 2
    rng = np.random.default_rng(int(seed))
    # Gaussian with std radius/2, as in the original paper's setup.
    offsets = rng.normal(0.0, radius / 2.0, size=(n_bits, 2, 2))
    return np.clip(np.rint(offsets), -radius, radius).astype(np.int64)


def _validate_pattern(pattern, patch_size):
    arr = np.asarray(pattern)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"pattern must contain integers, got dtype {arr.dtype}")
    if arr.ndim != 3 or arr.shape[1:] != (2, 2) or arr.shape[0] == 0:
        raise ValueError(f"pattern must have shape (n_bits, 2, 2), got {arr.shape}")
    radius = patch_size // 2
    if np.abs(arr).max() > radius:
        raise ValueError(
            f"pattern offsets must lie within +/-{radius} for patch_size={patch_size}")
    return arr.astype(np.int64)


def _validate_keypoints(keypoints):
    arr = np.asarray(keypoints)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if arr.dtype.kind not in "iu":
        # Accept float arrays only if every value is integral.
        if arr.dtype.kind != "f" or not np.isfinite(arr).all() \
                or not np.equal(arr, np.rint(arr)).all():
            raise ValueError("keypoints must be integer (row, col) pairs")
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"keypoints must have shape (N, 2), got {arr.shape}")
    return arr.astype(np.int64)


def filter_valid_keypoints(image_shape, keypoints, patch_size=31):
    """Return ``(valid_keypoints, valid_mask)`` for an image shape.

    A keypoint is valid when its whole patch fits inside the image.
    """
    patch_size = _validate_patch_size(patch_size)
    if len(image_shape) != 2:
        raise ValueError(f"image_shape must be (height, width), got {image_shape!r}")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height < 1 or width < 1:
        raise ValueError(f"image_shape must be positive, got {image_shape!r}")
    kps = _validate_keypoints(keypoints)
    radius = patch_size // 2
    mask = ((kps[:, 0] >= radius) & (kps[:, 0] < height - radius)
            & (kps[:, 1] >= radius) & (kps[:, 1] < width - radius))
    return kps[mask], mask


def _gaussian_blur(image, sigma):
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="edge")
    tmp = sum(w * padded[:, i:i + image.shape[1]] for i, w in enumerate(kernel))
    padded = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
    return sum(w * padded[i:i + image.shape[0], :] for i, w in enumerate(kernel))


def compute_brief(image, keypoints, pattern=None, patch_size=31,
                  smooth_sigma=2.0):
    """Return BRIEF descriptors as a uint8 array of shape ``(N, n_bits)``.

    Bit ``i`` is 1 when the smoothed intensity at ``keypoint +
    pattern[i, 0]`` is strictly less than at ``keypoint +
    pattern[i, 1]``.  Smoothing (``smooth_sigma``, default 2; pass 0
    to disable) makes single-pixel comparisons noise-tolerant, as in
    the paper.  Every keypoint's patch must fit inside the image, or
    ValueError is raised — filter first with
    :func:`filter_valid_keypoints`.
    """
    arr = _validate_image(image)
    patch_size = _validate_patch_size(patch_size)
    if pattern is None:
        pattern = generate_sampling_pattern(256, patch_size)
    pattern = _validate_pattern(pattern, patch_size)
    if isinstance(smooth_sigma, bool) or not isinstance(
            smooth_sigma, (int, float, np.floating)):
        raise ValueError(f"smooth_sigma must be a non-negative number, got {smooth_sigma!r}")
    smooth_sigma = float(smooth_sigma)
    if not np.isfinite(smooth_sigma) or smooth_sigma < 0:
        raise ValueError(f"smooth_sigma must be a non-negative number, got {smooth_sigma}")
    kps = _validate_keypoints(keypoints)
    if len(kps) == 0:
        return np.empty((0, len(pattern)), dtype=np.uint8)
    _, mask = filter_valid_keypoints(arr.shape, kps, patch_size)
    if not mask.all():
        bad = kps[~mask][0]
        raise ValueError(
            f"keypoint {tuple(bad)} is too close to the border for "
            f"patch_size={patch_size} on image shape {arr.shape}")
    smoothed = _gaussian_blur(arr, smooth_sigma) if smooth_sigma > 0 else arr
    rows = kps[:, 0][:, None, None] + pattern[None, :, :, 0]  # (N, n_bits, 2)
    cols = kps[:, 1][:, None, None] + pattern[None, :, :, 1]
    samples = smoothed[rows, cols]
    return (samples[:, :, 0] < samples[:, :, 1]).astype(np.uint8)


def _validate_descriptors(desc, name):
    arr = np.asarray(desc)
    if arr.dtype.kind not in "biu":
        raise ValueError(f"{name} must contain only 0/1 values, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D (N, n_bits), got shape {arr.shape}")
    if arr.size and not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0/1 values")
    return arr.astype(np.uint8)


def hamming_distance(a, b):
    """Return the Hamming distance between two binary descriptors.

    Both must be 1D arrays of equal length containing only 0/1.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError(
            f"descriptors must be non-empty 1D arrays of equal length, "
            f"got shapes {a.shape} and {b.shape}")
    _validate_descriptors(a[None, :], "a")
    _validate_descriptors(b[None, :], "b")
    return int(np.count_nonzero(a != b))


def match_descriptors(desc1, desc2, max_distance=None, cross_check=True):
    """Match descriptors by nearest Hamming distance.

    Returns a list of ``(i, j, distance)`` sorted by ascending
    distance, where ``desc1[i]`` matches ``desc2[j]``.  With
    ``cross_check`` (default) a match must be mutually nearest, which
    rejects many ambiguous matches.  ``max_distance`` optionally drops
    matches farther apart than that many bits.
    """
    d1 = _validate_descriptors(desc1, "desc1")
    d2 = _validate_descriptors(desc2, "desc2")
    if d1.shape[1] != d2.shape[1]:
        raise ValueError(
            f"descriptor lengths must match, got {d1.shape[1]} and {d2.shape[1]}")
    if max_distance is not None:
        if isinstance(max_distance, bool) or not isinstance(
                max_distance, (int, np.integer)):
            raise ValueError(f"max_distance must be a non-negative integer, got {max_distance!r}")
        max_distance = int(max_distance)
        if max_distance < 0:
            raise ValueError(f"max_distance must be a non-negative integer, got {max_distance}")
    if len(d1) == 0 or len(d2) == 0:
        return []
    # (N, M) Hamming distances via broadcasting.
    dist = np.count_nonzero(d1[:, None, :] != d2[None, :, :], axis=2)
    best_j = np.argmin(dist, axis=1)
    best_i = np.argmin(dist, axis=0)
    matches = []
    for i, j in enumerate(best_j):
        if cross_check and best_i[j] != i:
            continue
        distance = int(dist[i, j])
        if max_distance is not None and distance > max_distance:
            continue
        matches.append((int(i), int(j), distance))
    matches.sort(key=lambda m: (m[2], m[0], m[1]))
    return matches


def pack_descriptors(descriptors):
    """Pack binary descriptors into bytes: ``(N, n_bits)`` -> ``(N, ceil(n_bits/8))`` uint8."""
    desc = _validate_descriptors(descriptors, "descriptors")
    return np.packbits(desc, axis=1)
