"""Otsu thresholding from scratch (numpy only).

Otsu's method picks the grey level t that maximises the between-class
variance w0*w1*(mu0-mu1)^2 of the two classes {pixels <= t} and
{pixels > t} -- equivalently it minimises the within-class variance.
It is computed exactly from the 256-bin histogram in O(256).
"""
import numpy as np

_LUM = np.array([0.299, 0.587, 0.114])


def _gray_uint8(image):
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
    if arr.size == 0:
        raise ValueError("image must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("image must contain only finite values")
    if arr.min() < 0 or arr.max() > 255:
        raise ValueError(f"image values must be in [0, 255], got range [{arr.min()}, {arr.max()}]")
    return np.rint(arr).astype(np.uint8)


def histogram(image):
    """256-bin histogram (int64 counts) of a grayscale/RGB image."""
    return np.bincount(_gray_uint8(image).ravel(), minlength=256).astype(np.int64)


def between_class_variance(hist):
    """Between-class variance for every candidate threshold 0..255.

    Entry t is the variance for classes {<=t} vs {>t}; it is 0 where
    either class is empty.
    """
    hist = np.asarray(hist, dtype=np.float64)
    if hist.shape != (256,):
        raise ValueError(f"hist must have shape (256,), got {hist.shape}")
    if np.any(hist < 0) or not np.all(np.isfinite(hist)):
        raise ValueError("hist counts must be finite and >= 0")
    total = hist.sum()
    if total == 0:
        raise ValueError("hist must contain at least one pixel")
    levels = np.arange(256, dtype=np.float64)
    w0 = np.cumsum(hist) / total
    w1 = 1.0 - w0
    mu_total = (hist * levels).sum() / total
    mu_cum = np.cumsum(hist * levels) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = np.where(w0 > 0, mu_cum / np.where(w0 > 0, w0, 1), 0.0)
        mu1 = np.where(w1 > 0, (mu_total - mu_cum) / np.where(w1 > 0, w1, 1), 0.0)
    var = w0 * w1 * (mu0 - mu1) ** 2
    var[(w0 == 0) | (w1 == 0)] = 0.0
    return var


def otsu_threshold(image):
    """Optimal Otsu threshold in [0, 255] (smallest maximiser on ties).

    For a constant image every variance is 0 and the constant value
    itself is returned, so binarising gives an all-background mask.
    """
    img = _gray_uint8(image)
    if img.min() == img.max():
        return int(img.flat[0])
    var = between_class_variance(np.bincount(img.ravel(), minlength=256))
    return int(np.argmax(var))


def binarize(image, threshold=None, invert=False):
    """Boolean foreground mask: pixels > threshold (Otsu if None).

    With invert=True the darker class is foreground instead.
    """
    if not isinstance(invert, bool):
        raise ValueError(f"invert must be a bool, got {invert!r}")
    img = _gray_uint8(image)
    if threshold is None:
        threshold = otsu_threshold(img)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)):
        raise ValueError(f"threshold must be a number in [0, 255], got {threshold!r}")
    if not np.isfinite(threshold) or not 0 <= threshold <= 255:
        raise ValueError(f"threshold must be in [0, 255], got {threshold}")
    mask = img > threshold
    return ~mask if invert else mask


def class_statistics(image, threshold=None):
    """Dict describing the two Otsu classes at ``threshold``.

    Keys: threshold, background/foreground each with count, fraction
    and mean (mean is None for an empty class), separability
    (between-class variance / total variance, in [0, 1]).
    """
    img = _gray_uint8(image)
    if threshold is None:
        threshold = otsu_threshold(img)
    mask = binarize(img, threshold)
    total_var = float(img.astype(np.float64).var())
    bcv = float(between_class_variance(np.bincount(img.ravel(), minlength=256))[int(threshold)])
    stats = {"threshold": int(threshold),
             "separability": (bcv / total_var) if total_var > 0 else 0.0}
    for name, sel in (("background", ~mask), ("foreground", mask)):
        count = int(sel.sum())
        stats[name] = {
            "count": count,
            "fraction": count / img.size,
            "mean": float(img[sel].mean()) if count else None,
        }
    return stats
