"""GLCM and Haralick texture features, from scratch (numpy only).

The grey-level co-occurrence matrix (GLCM) counts how often pairs of
grey levels occur at a fixed offset (distance + angle) in an image.
Haralick features summarise that matrix into texture descriptors —
contrast, homogeneity, energy, correlation, entropy and friends —
which distinguish e.g. smooth, coarse, regular or random textures
even when their grey-level histograms are identical.

Two input conventions, kept explicit:

* :func:`glcm` takes an already-quantised integer image with values
  in ``[0, levels)``.
* :func:`quantize_image` / :func:`compute_features` take a grayscale
  image as float in ``[0, 1]`` or ``uint8`` in ``[0, 255]`` and
  quantise it to ``levels`` grey levels first.
"""

import numpy as np

_ANGLES = (0, 45, 90, 135)


def _validate_levels(levels):
    if isinstance(levels, bool) or not isinstance(levels, (int, np.integer)):
        raise ValueError(f"levels must be an integer >= 2, got {levels!r}")
    levels = int(levels)
    if levels < 2:
        raise ValueError(f"levels must be an integer >= 2, got {levels}")
    return levels


def quantize_image(image, levels=16):
    """Quantise a grayscale image to integer levels in ``[0, levels)``.

    Float images must lie in ``[0, 1]`` and ``uint8`` images in
    ``[0, 255]``; anything else raises ValueError rather than being
    silently rescaled.
    """
    levels = _validate_levels(levels)
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"image must be 2D grayscale, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("image must not be empty")
    if arr.dtype == np.uint8:
        scaled = arr.astype(np.float64) / 255.0
    elif arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError("image must contain only finite values")
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError(
                f"float image values must lie in [0, 1], got range "
                f"[{arr.min()}, {arr.max()}]")
        scaled = arr.astype(np.float64)
    else:
        raise ValueError(
            f"image must be float in [0, 1] or uint8 in [0, 255], got dtype {arr.dtype}")
    return np.minimum((scaled * levels).astype(np.int64), levels - 1)


def _offset(distance, angle):
    if isinstance(distance, bool) or not isinstance(distance, (int, np.integer)):
        raise ValueError(f"distance must be a positive integer, got {distance!r}")
    distance = int(distance)
    if distance < 1:
        raise ValueError(f"distance must be a positive integer, got {distance}")
    if angle not in _ANGLES:
        raise ValueError(f"angle must be one of {_ANGLES} degrees, got {angle!r}")
    return {0: (0, distance), 45: (-distance, distance),
            90: (-distance, 0), 135: (-distance, -distance)}[angle]


def glcm(quantized, levels, distance=1, angle=0, symmetric=True, normed=True):
    """Return the grey-level co-occurrence matrix of a quantised image.

    ``quantized`` must be a 2D integer array with values in
    ``[0, levels)``.  Entry ``[i, j]`` counts pixel pairs at the
    given ``distance``/``angle`` offset (0 = right, 45 = up-right,
    90 = up, 135 = up-left) with levels ``i`` then ``j``.  With
    ``symmetric`` (default) each pair is also counted reversed, making
    the matrix symmetric; with ``normed`` (default) it sums to 1.
    """
    levels = _validate_levels(levels)
    arr = np.asarray(quantized)
    if arr.ndim != 2:
        raise ValueError(f"quantized image must be 2D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("quantized image must not be empty")
    if arr.dtype.kind not in "iu":
        raise ValueError(
            f"quantized image must contain integers in [0, {levels}), "
            f"got dtype {arr.dtype}; use quantize_image first")
    if arr.min() < 0 or arr.max() >= levels:
        raise ValueError(
            f"quantized values must lie in [0, {levels}), got range "
            f"[{arr.min()}, {arr.max()}]")
    dr, dc = _offset(distance, angle)
    height, width = arr.shape
    r1 = slice(max(0, -dr), height - max(0, dr))
    r2 = slice(max(0, dr), height - max(0, -dr))
    c1 = slice(max(0, -dc), width - max(0, dc))
    c2 = slice(max(0, dc), width - max(0, -dc))
    first = arr[r1, c1].ravel().astype(np.int64)
    second = arr[r2, c2].ravel().astype(np.int64)
    if first.size == 0:
        raise ValueError(
            f"distance {distance} at angle {angle} leaves no pixel pairs "
            f"in an image of shape {arr.shape}")
    matrix = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(matrix, (first, second), 1.0)
    if symmetric:
        matrix = matrix + matrix.T
    if normed:
        matrix = matrix / matrix.sum()
    return matrix


def haralick_features(matrix):
    """Return Haralick texture features of a GLCM as a dict.

    The matrix is normalised to sum to 1 internally, so raw counts
    are accepted.  Features: ``contrast``, ``dissimilarity``,
    ``homogeneity``, ``energy``, ``asm`` (angular second moment),
    ``correlation``, ``entropy`` (bits), ``max_probability``,
    ``mean`` and ``std`` of the row marginal.  Correlation is defined
    as 1.0 when both marginals have zero variance (constant texture).
    """
    arr = np.asarray(matrix)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"GLCM must be numeric, got dtype {arr.dtype}")
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 2:
        raise ValueError(f"GLCM must be square with size >= 2, got shape {arr.shape}")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("GLCM must contain only finite values")
    if (arr < 0).any():
        raise ValueError("GLCM entries must be non-negative")
    total = arr.sum()
    if total <= 0:
        raise ValueError("GLCM must have a positive sum")
    p = arr / total
    levels = p.shape[0]
    i, j = np.mgrid[0:levels, 0:levels].astype(np.float64)
    diff = i - j
    asm = float(np.sum(p ** 2))
    row_marginal = p.sum(axis=1)
    col_marginal = p.sum(axis=0)
    levels_idx = np.arange(levels, dtype=np.float64)
    mean_i = float(np.sum(levels_idx * row_marginal))
    mean_j = float(np.sum(levels_idx * col_marginal))
    std_i = float(np.sqrt(np.sum((levels_idx - mean_i) ** 2 * row_marginal)))
    std_j = float(np.sqrt(np.sum((levels_idx - mean_j) ** 2 * col_marginal)))
    if std_i == 0.0 and std_j == 0.0:
        correlation = 1.0
    elif std_i == 0.0 or std_j == 0.0:
        correlation = 0.0
    else:
        correlation = float(
            np.sum((i - mean_i) * (j - mean_j) * p) / (std_i * std_j))
    nonzero = p[p > 0]
    return {
        "contrast": float(np.sum(diff ** 2 * p)),
        "dissimilarity": float(np.sum(np.abs(diff) * p)),
        "homogeneity": float(np.sum(p / (1.0 + diff ** 2))),
        "energy": float(np.sqrt(asm)),
        "asm": asm,
        "correlation": correlation,
        "entropy": float(-np.sum(nonzero * np.log2(nonzero))),
        "max_probability": float(p.max()),
        "mean": mean_i,
        "std": std_i,
    }


def compute_features(image, levels=16, distances=(1,), angles=(0, 45, 90, 135)):
    """Return Haralick features averaged over distances and angles.

    ``image`` is float in ``[0, 1]`` or ``uint8`` in ``[0, 255]``; it
    is quantised to ``levels`` grey levels, a symmetric normed GLCM
    is built for each (distance, angle) pair, and the per-GLCM
    feature dicts are averaged — the usual rotation-robust summary.
    """
    quantized = quantize_image(image, levels)
    distances = list(distances)
    angles = list(angles)
    if not distances:
        raise ValueError("distances must not be empty")
    if not angles:
        raise ValueError("angles must not be empty")
    feature_dicts = [
        haralick_features(glcm(quantized, levels, d, a))
        for d in distances for a in angles
    ]
    return {key: float(np.mean([f[key] for f in feature_dicts]))
            for key in feature_dicts[0]}
