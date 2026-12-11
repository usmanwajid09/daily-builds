"""Mixup image augmentation, from scratch (numpy only).

Mixup (Zhang et al., 2018) trains on convex combinations of pairs of
examples: ``x = lam * x1 + (1 - lam) * x2`` with the label mixed the
same way, where ``lam ~ Beta(alpha, alpha)``.  It smooths decision
boundaries, improves calibration and robustness, and is a one-line
regulariser in most image-classification pipelines.

Here: sampling lambda, mixing a pair (with scalar or one-hot labels),
mixing a whole batch against a shuffled copy of itself, and the mixup
cross-entropy loss (the same convex combination of the two losses).
Everything is seedable, so augmentation is reproducible.
"""

import numpy as np


def _validate_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(
            alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"alpha must be a number, got {alpha!r}")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError(f"alpha must be positive, got {alpha}")
    return float(alpha)


def _validate_lambda(lam):
    if isinstance(lam, bool) or not isinstance(
            lam, (int, float, np.integer, np.floating)):
        raise ValueError(f"lam must be a number in [0, 1], got {lam!r}")
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    return float(lam)


def _validate_array(values, name):
    arr = np.asarray(values)
    if arr.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    arr = arr.astype(np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def sample_lambda(alpha=0.2, seed=None):
    """Draw lam ~ Beta(alpha, alpha); alpha -> 0 gives lam near 0 or 1."""
    alpha = _validate_alpha(alpha)
    rng = np.random.default_rng(seed)
    return float(rng.beta(alpha, alpha))


def mixup_pair(image1, image2, label1, label2, alpha=0.2, lam=None,
               seed=None):
    """Mix two images and labels; returns (mixed_image, mixed_label, lam).

    Labels may be scalars or equal-shape vectors (e.g. one-hot); the
    mixed label is the same convex combination as the image.
    """
    first = _validate_array(image1, "image1")
    second = _validate_array(image2, "image2")
    if first.shape != second.shape:
        raise ValueError(
            f"images must have equal shape, got {first.shape} and {second.shape}")
    y1 = _validate_array(label1, "label1")
    y2 = _validate_array(label2, "label2")
    if y1.shape != y2.shape:
        raise ValueError(
            f"labels must have equal shape, got {y1.shape} and {y2.shape}")
    lam = sample_lambda(alpha, seed=seed) if lam is None else _validate_lambda(lam)
    mixed_image = lam * first + (1.0 - lam) * second
    mixed_label = lam * y1 + (1.0 - lam) * y2
    if mixed_label.ndim == 0:
        mixed_label = float(mixed_label)
    return mixed_image, mixed_label, lam


def mixup_batch(images, labels, alpha=0.2, lam=None, seed=None):
    """Mix a batch against a shuffled copy of itself (original mixup).

    Returns (mixed_images, labels_a, labels_b, lam): train with
    ``lam * loss(pred, labels_a) + (1 - lam) * loss(pred, labels_b)``.
    One lambda is drawn for the whole batch, as in the paper.
    """
    batch = _validate_array(images, "images")
    if batch.ndim < 2:
        raise ValueError(
            f"images must be a batch (N, ...), got shape {batch.shape}")
    if batch.shape[0] < 2:
        raise ValueError("batch must contain at least 2 images to mix")
    labels = np.asarray(labels)
    if labels.shape[0] != batch.shape[0]:
        raise ValueError(
            f"labels length {labels.shape[0]} != batch size {batch.shape[0]}")
    lam = sample_lambda(alpha, seed=seed) if lam is None else _validate_lambda(lam)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(batch.shape[0])
    mixed = lam * batch + (1.0 - lam) * batch[permutation]
    return mixed, labels, labels[permutation], lam


def mixup_cross_entropy(logits, labels_a, labels_b, lam):
    """lam * CE(logits, labels_a) + (1 - lam) * CE(logits, labels_b).

    ``logits`` is (N, classes); labels are integer class indices.
    """
    logits = _validate_array(logits, "logits")
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2D (N, classes), got {logits.shape}")
    lam = _validate_lambda(lam)
    losses = []
    for name, labels in (("labels_a", labels_a), ("labels_b", labels_b)):
        labels = np.asarray(labels)
        if labels.shape != (logits.shape[0],):
            raise ValueError(
                f"{name} must have shape ({logits.shape[0]},), got {labels.shape}")
        if labels.dtype.kind not in "iu" or (labels < 0).any() \
                or (labels >= logits.shape[1]).any():
            raise ValueError(f"{name} must be class indices in "
                             f"[0, {logits.shape[1]})")
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        losses.append(-log_probs[np.arange(len(labels)), labels].mean())
    return float(lam * losses[0] + (1.0 - lam) * losses[1])
