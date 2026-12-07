"""Local Binary Pattern texture description (numpy only).

For each interior pixel, its 8 neighbours are thresholded against
the centre value, giving an 8-bit code.  Codes with at most two
0/1 transitions around the circle are *uniform* patterns (spots,
edges, corners -- the structures real textures are made of); there
are 58 of them, and all non-uniform codes share one extra bin, so a
texture is summarised by a 59-bin histogram.  Histograms are
compared with the chi-square distance for nearest-neighbour texture
classification.
"""

import numpy as np

# Neighbour offsets, clockwise from top-left; bit i uses offset i.
_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def _validate_image(image):
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError(f"image must be 2D (H, W), got shape {img.shape}")
    if img.shape[0] < 3 or img.shape[1] < 3:
        raise ValueError("image must be at least 3x3 for LBP")
    if not np.all(np.isfinite(img)):
        raise ValueError("image must contain only finite values")
    return img


def _uniform_bin_table():
    """Map each of the 256 codes to a bin: 0-57 uniform, 58 other."""
    table = np.full(256, 58, dtype=np.int64)
    next_bin = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            table[code] = next_bin
            next_bin += 1
    return table


_UNIFORM_TABLE = _uniform_bin_table()
N_BINS = 59


def lbp_codes(image):
    """8-bit LBP code per interior pixel; shape ``(H-2, W-2)``."""
    img = _validate_image(image)
    centre = img[1:-1, 1:-1]
    codes = np.zeros(centre.shape, dtype=np.int64)
    h, w = img.shape
    for bit, (dy, dx) in enumerate(_OFFSETS):
        neighbour = img[1 + dy: h - 1 + dy, 1 + dx: w - 1 + dx]
        codes |= (neighbour >= centre).astype(np.int64) << bit
    return codes


def lbp_histogram(image, normalize=True):
    """59-bin uniform-pattern histogram of ``image`` (float64)."""
    bins = _UNIFORM_TABLE[lbp_codes(image)]
    hist = np.bincount(bins.ravel(), minlength=N_BINS).astype(np.float64)
    if normalize:
        hist /= hist.sum()
    return hist


def chi_square_distance(hist_a, hist_b):
    """Chi-square distance ``sum (a-b)^2 / (a+b)`` (0/0 terms are 0)."""
    a = np.asarray(hist_a, dtype=np.float64)
    b = np.asarray(hist_b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or a.size == 0:
        raise ValueError("histograms must be non-empty 1D arrays of equal shape")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("histograms must contain only finite values")
    if a.min() < 0 or b.min() < 0:
        raise ValueError("histogram bins must be non-negative")
    denom = a + b
    terms = np.where(denom > 0, (a - b) ** 2 / np.maximum(denom, 1e-12), 0.0)
    return float(terms.sum())


def classify_texture(query_image, reference_images, labels):
    """Label of the reference whose LBP histogram is closest (chi-square)."""
    refs = list(reference_images)
    labels = list(labels)
    if not refs:
        raise ValueError("reference_images must be non-empty")
    if len(refs) != len(labels):
        raise ValueError("reference_images and labels must have equal length")
    query_hist = lbp_histogram(query_image)
    distances = [chi_square_distance(query_hist, lbp_histogram(r)) for r in refs]
    return labels[int(np.argmin(distances))]


def make_texture(kind, size=64, seed=0, noise=8.0):
    """Synthetic grayscale texture (uint8): 'stripes_h', 'stripes_v',
    'checker', 'dots' or 'noise', with Gaussian noise of std ``noise``."""
    if kind not in ("stripes_h", "stripes_v", "checker", "dots", "noise"):
        raise ValueError(f"unknown texture kind {kind!r}")
    if not isinstance(size, (int, np.integer)) or size < 8:
        raise ValueError("size must be an integer >= 8")
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be a non-negative finite number")
    yy, xx = np.mgrid[0:size, 0:size]
    if kind == "stripes_h":
        img = np.where((yy // 4) % 2 == 0, 200.0, 60.0)
    elif kind == "stripes_v":
        img = np.where((xx // 4) % 2 == 0, 200.0, 60.0)
    elif kind == "checker":
        img = np.where(((yy // 4) + (xx // 4)) % 2 == 0, 200.0, 60.0)
    elif kind == "dots":
        img = np.full((size, size), 70.0)
        img[(yy % 12 - 6) ** 2 + (xx % 12 - 6) ** 2 <= 9] = 210.0
    else:
        img = np.full((size, size), 130.0)
    rng = np.random.default_rng(seed)
    img = img + rng.normal(0.0, noise if kind != "noise" else max(noise, 35.0), img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)
