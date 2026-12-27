"""Histogram equalization from scratch (numpy only).

Images are 2-D float arrays in [0, 1] (uint8 converted by /255). The
equalizer builds the intensity histogram, its CDF, and maps each intensity
through the normalized CDF so the output histogram is roughly flat and
contrast is spread over the full range. A constant image is returned
unchanged (its CDF mapping would be degenerate).
"""
import numpy as np

def _as_image(image):
    a = np.asarray(image)
    if a.ndim != 2 or a.size == 0:
        raise ValueError("image must be a non-empty 2-D array")
    if a.dtype == np.uint8:
        return a.astype(float) / 255.0
    a = a.astype(float)
    if not np.all(np.isfinite(a)):
        raise ValueError("image must contain only finite values")
    if a.min() < 0.0 or a.max() > 1.0:
        raise ValueError("float image values must lie in [0, 1]")
    return a

def _check_bins(num_bins):
    if not isinstance(num_bins, (int, np.integer)) or num_bins < 2:
        raise ValueError("num_bins must be an integer >= 2")
    return int(num_bins)

def compute_histogram(image, num_bins=256):
    """Return ``(counts, bin_centres)`` for intensities in [0, 1]."""
    img = _as_image(image)
    num_bins = _check_bins(num_bins)
    counts, edges = np.histogram(img, bins=num_bins, range=(0.0, 1.0))
    centres = 0.5 * (edges[:-1] + edges[1:])
    return counts.astype(int), centres

def compute_cdf(counts):
    """Normalized cumulative distribution of histogram counts, in [0, 1]."""
    c = np.asarray(counts, dtype=float)
    if c.ndim != 1 or c.size == 0 or np.any(c < 0) or c.sum() == 0:
        raise ValueError("counts must be a non-empty 1-D array with positive total")
    return np.cumsum(c) / c.sum()

def equalization_mapping(image, num_bins=256):
    """Lookup table mapping each intensity bin to its equalized value."""
    counts, _ = compute_histogram(image, num_bins)
    cdf = compute_cdf(counts)
    occupied = counts > 0
    if occupied.sum() <= 1:
        return np.linspace(0.0, 1.0, len(counts))  # constant image: identity
    cdf_min = cdf[occupied].min()
    return np.clip((cdf - cdf_min) / (1.0 - cdf_min), 0.0, 1.0)

def equalize_histogram(image, num_bins=256):
    """Return the histogram-equalized image, float in [0, 1]."""
    img = _as_image(image)
    num_bins = _check_bins(num_bins)
    if img.min() == img.max():
        return img.copy()
    mapping = equalization_mapping(img, num_bins)
    idx = np.minimum((img * num_bins).astype(int), num_bins - 1)
    return mapping[idx]

histogram_equalization = equalize_histogram

def contrast_metrics(image):
    """Mean, std, entropy (bits), min/max and dynamic range of an image."""
    img = _as_image(image)
    counts, _ = compute_histogram(img, 256)
    p = counts[counts > 0] / counts.sum()
    return {"mean": float(img.mean()), "std": float(img.std()),
            "entropy_bits": float(-(p * np.log2(p)).sum()),
            "min": float(img.min()), "max": float(img.max()),
            "dynamic_range": float(img.max() - img.min())}
