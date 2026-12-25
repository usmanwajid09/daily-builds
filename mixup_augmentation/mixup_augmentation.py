"""Mixup and CutMix augmentation for tabular / image batches (numpy).

Mixup (Zhang et al., 2018) trains on convex combinations of pairs of
examples: ``x = lam*x_i + (1-lam)*x_j`` with the same combination of
their labels, where ``lam ~ Beta(alpha, alpha)``.  Labels come back as
soft (one-hot mixed) targets, so use a loss that accepts soft labels
(e.g. cross-entropy against a distribution), not plain class indices.

CutMix (Yun et al., 2019) instead pastes a rectangular patch from one
image over another and mixes the labels in proportion to the pasted
area.  It needs image-shaped input ``(N, H, W)`` or ``(N, H, W, C)``.

Both take ``seed`` (int, ``numpy.random.Generator`` or ``None``) so a
batch is reproducible, never mutate their inputs, and validate shapes,
finiteness and label ranges with clear ``ValueError`` messages.
"""

from __future__ import annotations

import numpy as np

__all__ = ["one_hot", "sample_lambda", "mixup", "cutmix"]


def _rng(seed):
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        return np.random.default_rng()
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(
            f"seed must be an int, a numpy Generator or None, got {seed!r}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.default_rng(int(seed))


def _validate_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(
            alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"alpha must be a number, got {alpha!r}")
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"alpha must be positive and finite, got {alpha}")
    return alpha


def _validate_X(X, min_ndim, what):
    try:
        X = np.asarray(X, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"X must be a numeric array, got {type(X).__name__}") from None
    if X.ndim < min_ndim:
        raise ValueError(
            f"X for {what} must have at least {min_ndim} dimensions "
            f"(batch first), got shape {X.shape}")
    if X.shape[0] < 2:
        raise ValueError(
            f"X needs at least 2 examples to mix, got {X.shape[0]}")
    if 0 in X.shape:
        raise ValueError(f"X must not have empty dimensions, got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values (no NaN/inf)")
    return X


def _validate_num_classes(num_classes, minimum):
    if num_classes is None:
        return minimum
    if isinstance(num_classes, bool) or not isinstance(
            num_classes, (int, np.integer)):
        raise ValueError(f"num_classes must be an integer, got {num_classes!r}")
    if num_classes < minimum:
        raise ValueError(
            f"num_classes must be at least {minimum} for these labels, "
            f"got {num_classes}")
    return int(num_classes)


def one_hot(y, num_classes=None):
    """One-hot encode integer class labels ``y`` -> float array (N, C)."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be a 1-D array of labels, got shape {y.shape}")
    if y.size == 0:
        raise ValueError("y must not be empty")
    if y.dtype == bool or not np.issubdtype(y.dtype, np.integer):
        # Accept float arrays that hold whole numbers, reject the rest.
        try:
            yf = y.astype(float)
        except (TypeError, ValueError):
            raise ValueError(f"y must contain integer labels, got {y!r}") from None
        if not np.all(np.isfinite(yf)) or not np.all(yf == np.floor(yf)):
            raise ValueError(f"y must contain integer labels, got {y!r}")
        y = yf.astype(int)
    if np.any(y < 0):
        raise ValueError(f"labels must be non-negative, got min {y.min()}")
    classes = _validate_num_classes(num_classes, int(y.max()) + 1)
    out = np.zeros((y.shape[0], classes), dtype=float)
    out[np.arange(y.shape[0]), y] = 1.0
    return out


def _soft_labels(y, n, num_classes):
    """Return soft label matrix (n, C) from int labels or a soft matrix."""
    y = np.asarray(y)
    if y.ndim == 2:
        try:
            soft = y.astype(float)
        except (TypeError, ValueError):
            raise ValueError("2-D y must be a numeric soft-label matrix") from None
        if soft.shape[0] != n or soft.shape[1] < 1:
            raise ValueError(
                f"soft y must have shape ({n}, num_classes), got {soft.shape}")
        if not np.all(np.isfinite(soft)) or np.any(soft < 0):
            raise ValueError("soft y entries must be finite and non-negative")
        if not np.allclose(soft.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("each row of soft y must sum to 1")
        classes = _validate_num_classes(num_classes, soft.shape[1])
        if classes != soft.shape[1]:
            raise ValueError(
                f"num_classes={classes} does not match soft y width "
                f"{soft.shape[1]}")
        return soft.copy()
    if y.ndim != 1 or y.shape[0] != n:
        raise ValueError(
            f"y must be {n} integer labels or a ({n}, C) soft matrix, "
            f"got shape {y.shape}")
    return one_hot(y, num_classes)


def sample_lambda(alpha, seed=None):
    """Sample ``lam ~ Beta(alpha, alpha)``, folded to ``[0.5, 1]``.

    Folding (``max(lam, 1-lam)``) is the usual mixup convention: the
    first example of each pair always dominates, which keeps the
    augmented batch closer to the original data.
    """
    alpha = _validate_alpha(alpha)
    lam = float(_rng(seed).beta(alpha, alpha))
    return max(lam, 1.0 - lam)


def mixup(X, y, alpha=0.2, seed=None, num_classes=None):
    """Mix a batch: return ``(X_mixed, y_soft, lam, perm)``.

    ``X`` is ``(N, ...)`` (tabular ``(N, D)`` or images
    ``(N, H, W, C)``); ``y`` is ``N`` integer labels or an ``(N, C)``
    soft-label matrix.  Row ``i`` of the result mixes example ``i``
    with example ``perm[i]`` using the single batch-wide ``lam``.
    """
    alpha = _validate_alpha(alpha)
    X = _validate_X(X, 2, "mixup")
    soft = _soft_labels(y, X.shape[0], num_classes)
    rng = _rng(seed)
    lam = max(float(rng.beta(alpha, alpha)), 0.0)
    lam = max(lam, 1.0 - lam)
    perm = rng.permutation(X.shape[0])
    X_mixed = lam * X + (1.0 - lam) * X[perm]
    y_soft = lam * soft + (1.0 - lam) * soft[perm]
    return X_mixed, y_soft, lam, perm


def cutmix(X, y, alpha=1.0, seed=None, num_classes=None):
    """CutMix a batch of images.

    ``X`` is ``(N, H, W)`` or ``(N, H, W, C)``.  One random rectangle
    (same for the whole batch, as in the paper) is replaced by the
    matching patch from the permuted partner image.  Returns
    ``(X_mixed, y_soft, lam, perm, bbox)`` where ``bbox`` is
    ``(r0, r1, c0, c1)`` (end-exclusive) and ``lam`` is corrected to
    the fraction of pixels *kept* from the original image, which is
    the weight used for the labels.
    """
    alpha = _validate_alpha(alpha)
    X = _validate_X(X, 3, "cutmix")
    if X.ndim > 4:
        raise ValueError(
            f"X for cutmix must be (N, H, W) or (N, H, W, C), "
            f"got shape {X.shape}")
    soft = _soft_labels(y, X.shape[0], num_classes)
    rng = _rng(seed)
    lam = float(rng.beta(alpha, alpha))
    perm = rng.permutation(X.shape[0])
    height, width = X.shape[1], X.shape[2]
    # Patch side lengths from lam: cut area fraction is 1 - lam.
    cut_ratio = np.sqrt(max(0.0, 1.0 - lam))
    cut_h = int(round(height * cut_ratio))
    cut_w = int(round(width * cut_ratio))
    centre_r = int(rng.integers(0, height))
    centre_c = int(rng.integers(0, width))
    r0 = min(max(centre_r - cut_h // 2, 0), height)
    r1 = min(max(centre_r + (cut_h - cut_h // 2), 0), height)
    c0 = min(max(centre_c - cut_w // 2, 0), width)
    c1 = min(max(centre_c + (cut_w - cut_w // 2), 0), width)
    X_mixed = X.copy()
    if r1 > r0 and c1 > c0:
        X_mixed[:, r0:r1, c0:c1] = X[perm][:, r0:r1, c0:c1]
    kept = 1.0 - ((r1 - r0) * (c1 - c0)) / float(height * width)
    y_soft = kept * soft + (1.0 - kept) * soft[perm]
    return X_mixed, y_soft, kept, perm, (r0, r1, c0, c1)
