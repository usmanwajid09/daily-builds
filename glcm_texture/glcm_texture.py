"""GLCM texture analysis (Haralick features) from scratch with NumPy.

Quantise a grayscale image to ``levels`` gray levels, count how often
pixel pairs at a given offset co-occur, normalise to probabilities,
then derive contrast / homogeneity / energy / correlation / entropy.
Smooth textures score high homogeneity and energy; busy textures
score high contrast and entropy.
"""

import numpy as np


def _quantize(image, levels):
    img = np.asarray(image, dtype=float)
    if img.ndim != 2:
        raise ValueError("image must be a 2D array")
    if img.size == 0:
        raise ValueError("image must not be empty")
    if not np.all(np.isfinite(img)):
        raise ValueError("image must contain only finite values")
    if int(levels) != levels or levels < 2:
        raise ValueError("levels must be an integer >= 2")
    lo, hi = img.min(), img.max()
    if hi == lo:
        return np.zeros(img.shape, dtype=int)
    scaled = (img - lo) / (hi - lo) * (levels - 1)
    return np.round(scaled).astype(int)


def compute_glcm(image, levels=8, offset=(0, 1), symmetric=True):
    """Normalised GLCM for one (dy, dx) offset; entries sum to 1."""
    q = _quantize(image, levels)
    dy, dx = offset
    if dy == 0 and dx == 0:
        raise ValueError("offset must not be (0, 0)")
    h, w = q.shape
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    if y1 <= y0 or x1 <= x0:
        raise ValueError("offset is larger than the image")
    a = q[y0:y1, x0:x1].ravel()
    b = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
    glcm = np.zeros((levels, levels), dtype=float)
    np.add.at(glcm, (a, b), 1.0)
    if symmetric:
        glcm = glcm + glcm.T
    total = glcm.sum()
    if total == 0:
        raise ValueError("no pixel pairs for this offset")
    return glcm / total


def glcm_features(glcm):
    """Haralick-style features from a normalised GLCM."""
    p = np.asarray(glcm, dtype=float)
    if p.ndim != 2 or p.shape[0] != p.shape[1]:
        raise ValueError("glcm must be a square 2D array")
    if np.any(p < 0) or p.sum() <= 0:
        raise ValueError("glcm entries must be non-negative with positive sum")
    p = p / p.sum()
    levels = p.shape[0]
    i, j = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff = i - j
    contrast = float(np.sum(p * diff ** 2))
    dissimilarity = float(np.sum(p * np.abs(diff)))
    homogeneity = float(np.sum(p / (1.0 + diff ** 2)))
    asm = float(np.sum(p ** 2))
    energy = float(np.sqrt(asm))
    nz = p[p > 0]
    entropy = float(-np.sum(nz * np.log2(nz)))
    mu_i = float(np.sum(i * p)); mu_j = float(np.sum(j * p))
    sd_i = float(np.sqrt(np.sum(p * (i - mu_i) ** 2)))
    sd_j = float(np.sqrt(np.sum(p * (j - mu_j) ** 2)))
    if sd_i == 0 or sd_j == 0:
        correlation = 1.0
    else:
        correlation = float(np.sum(p * (i - mu_i) * (j - mu_j)) / (sd_i * sd_j))
    return {"contrast": contrast, "dissimilarity": dissimilarity,
            "homogeneity": homogeneity, "asm": asm, "energy": energy,
            "entropy": entropy, "correlation": correlation}


def texture_features(image, levels=8, offsets=((0, 1), (1, 0), (1, 1), (-1, 1))):
    """Average GLCM features over several offsets (rotation-robust)."""
    if not offsets:
        raise ValueError("at least one offset is required")
    feats = [glcm_features(compute_glcm(image, levels, off)) for off in offsets]
    return {k: float(np.mean([f[k] for f in feats])) for k in feats[0]}
