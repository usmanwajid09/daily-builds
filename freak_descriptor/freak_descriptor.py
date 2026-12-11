"""FREAK-style binary descriptor, simplified, from scratch (numpy only).

FREAK (Fast Retina Keypoint) describes a patch by comparing smoothed
intensities at pairs of points laid out like a retina: dense near the
centre, sparser toward the edge, with larger smoothing for the outer
points.  Each comparison ``I(p1) > I(p2)`` becomes one bit, so matching
two descriptors is a Hamming distance (XOR + popcount) -- very fast.

This simplified version keeps the retinal sampling pattern, per-point
smoothing (a Gaussian-blurred patch sampled bilinearly, with extra blur
for outer rings), a fixed deterministic set of comparison pairs, and
brute-force Hamming matching with a ratio test.  It omits the original's
orientation estimation, so it is not rotation invariant; it *is*
invariant to adding a constant brightness or scaling contrast by a
positive factor, because only intensity orderings are stored.
"""

import numpy as np

# (radius as a fraction of the patch half-size, number of points)
_RINGS = [(0.0, 1), (0.2, 6), (0.4, 8), (0.6, 12), (0.8, 16), (1.0, 20)]


def _validate_patch(patch):
    arr = np.asarray(patch)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"patch must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"patch must be 2D, got shape {arr.shape}")
    if min(arr.shape) < 8:
        raise ValueError(f"patch must be at least 8x8, got shape {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("patch must contain only finite values")
    return arr


def _validate_bits(descriptor_bits):
    if isinstance(descriptor_bits, bool) or not isinstance(
            descriptor_bits, (int, np.integer)):
        raise ValueError(
            f"descriptor_bits must be a positive integer, got {descriptor_bits!r}")
    if descriptor_bits <= 0:
        raise ValueError(
            f"descriptor_bits must be positive, got {descriptor_bits}")
    return int(descriptor_bits)


def retinal_sampling_pattern():
    """Return (points, radii): sampling points in [-1, 1]^2 (x, y) order.

    Points sit on concentric rings, dense at the centre and sparse at
    the edge, mimicking retinal ganglion-cell density.  ``radii`` is the
    ring radius of each point (used to pick its smoothing amount).
    """
    points, radii = [], []
    for ring_index, (radius, count) in enumerate(_RINGS):
        if count == 1:
            points.append((0.0, 0.0))
            radii.append(0.0)
            continue
        # Offset each ring so points do not line up radially.
        offset = ring_index * 0.37
        for k in range(count):
            angle = offset + 2.0 * np.pi * k / count
            points.append((radius * np.cos(angle), radius * np.sin(angle)))
            radii.append(radius)
    return np.array(points), np.array(radii)


def comparison_pairs(descriptor_bits=256):
    """Deterministic (descriptor_bits, 2) index pairs into the pattern."""
    descriptor_bits = _validate_bits(descriptor_bits)
    n_points = len(retinal_sampling_pattern()[0])
    all_pairs = [(i, j) for i in range(n_points) for j in range(n_points)
                 if i != j]
    if descriptor_bits > len(all_pairs):
        raise ValueError(
            f"descriptor_bits must be <= {len(all_pairs)}, got {descriptor_bits}")
    rng = np.random.default_rng(0)  # fixed: every descriptor uses same pairs
    chosen = rng.choice(len(all_pairs), size=descriptor_bits, replace=False)
    return np.array([all_pairs[i] for i in chosen])


def _gaussian_blur(image, sigma):
    if sigma <= 0:
        return image.copy()
    radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    padded = np.pad(image, ((0, 0), (radius, radius)), mode="edge")
    blurred = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="valid"), 1, padded)
    padded = np.pad(blurred, ((radius, radius), (0, 0)), mode="edge")
    return np.apply_along_axis(
        lambda col: np.convolve(col, kernel, mode="valid"), 0, padded)


def _bilinear_sample(image, xs, ys):
    rows, cols = image.shape
    xs = np.clip(xs, 0.0, cols - 1.0)
    ys = np.clip(ys, 0.0, rows - 1.0)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    x1, y1 = np.minimum(x0 + 1, cols - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = xs - x0, ys - y0
    return ((image[y0, x0] * (1 - fx) + image[y0, x1] * fx) * (1 - fy)
            + (image[y1, x0] * (1 - fx) + image[y1, x1] * fx) * fy)


def sample_retina(patch):
    """Smoothed intensity at each retinal sampling point of ``patch``.

    Outer points are read from a more strongly blurred copy, mirroring
    FREAK's larger receptive fields away from the centre.
    """
    arr = _validate_patch(patch)
    points, radii = retinal_sampling_pattern()
    rows, cols = arr.shape
    centre_x, centre_y = (cols - 1) / 2.0, (rows - 1) / 2.0
    half = min(centre_x, centre_y)
    xs = centre_x + points[:, 0] * half
    ys = centre_y + points[:, 1] * half
    base_sigma = max(0.5, half / 16.0)
    values = np.empty(len(points))
    for radius in np.unique(radii):
        mask = radii == radius
        blurred = _gaussian_blur(arr, base_sigma * (0.5 + radius))
        values[mask] = _bilinear_sample(blurred, xs[mask], ys[mask])
    return values


def freak_descriptor(patch, descriptor_bits=256):
    """Return the binary descriptor of ``patch`` as a uint8 0/1 array."""
    descriptor_bits = _validate_bits(descriptor_bits)
    values = sample_retina(patch)
    pairs = comparison_pairs(descriptor_bits)
    return (values[pairs[:, 0]] > values[pairs[:, 1]]).astype(np.uint8)


def pack_descriptor(descriptor):
    """Pack a 0/1 descriptor array into bytes (uint8 array)."""
    arr = np.asarray(descriptor)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"descriptor must be a non-empty 1D array, got {arr.shape}")
    if not np.isin(arr, (0, 1)).all():
        raise ValueError("descriptor must contain only 0/1 values")
    return np.packbits(arr.astype(np.uint8))


def _validate_descriptor(descriptor, name):
    arr = np.asarray(descriptor)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got {arr.shape}")
    if not np.isin(arr, (0, 1)).all():
        raise ValueError(f"{name} must contain only 0/1 values")
    return arr.astype(np.uint8)


def hamming_distance(first, second):
    """Number of differing bits between two equal-length descriptors."""
    a = _validate_descriptor(first, "first")
    b = _validate_descriptor(second, "second")
    if a.shape != b.shape:
        raise ValueError(
            f"descriptors must have equal length, got {a.size} and {b.size}")
    return int(np.count_nonzero(a != b))


def match_descriptors(query, train, ratio=0.8):
    """Brute-force Hamming matching with Lowe's ratio test.

    ``query``/``train`` are (n, bits)/(m, bits) 0/1 arrays.  Returns a
    list of (query_index, train_index, distance) keeping only matches
    whose best distance is < ``ratio`` * second-best distance.
    """
    query = np.asarray(query)
    train = np.asarray(train)
    for name, arr in (("query", query), ("train", train)):
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"{name} must be a non-empty 2D array, got {arr.shape}")
        if not np.isin(arr, (0, 1)).all():
            raise ValueError(f"{name} must contain only 0/1 values")
    if query.shape[1] != train.shape[1]:
        raise ValueError("query and train descriptors must have equal bit length")
    if train.shape[0] < 2:
        raise ValueError("train must contain at least 2 descriptors for ratio test")
    if not (0.0 < ratio <= 1.0):
        raise ValueError(f"ratio must be in (0, 1], got {ratio}")
    distances = np.count_nonzero(
        query[:, None, :] != train[None, :, :], axis=2)
    matches = []
    for i in range(query.shape[0]):
        order = np.argsort(distances[i])
        best, second = distances[i, order[0]], distances[i, order[1]]
        if best < ratio * second:
            matches.append((i, int(order[0]), int(best)))
    return matches
