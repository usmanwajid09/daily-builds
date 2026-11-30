"""GrabCut-style foreground segmentation, numpy only.

Implements the core GrabCut loop on grayscale images:

1. Initialise labels from a user rectangle (inside = probable
   foreground, outside = background).
2. Fit a small Gaussian mixture model (GMM) to the foreground and
   background pixel values.
3. Re-assign labels by minimising an energy with a data term (GMM
   negative log-likelihood) and a smoothness term that penalises
   label changes between neighbouring pixels.  The minimisation uses
   iterated conditional modes (ICM) sweeps, a graph-cut approximation.
4. Repeat steps 2-3 until the labels stop changing.

Only numpy is used; there is no OpenCV dependency.
"""

import numpy as np

__all__ = [
    "segment",
    "iou_score",
    "fit_gmm",
    "gmm_negative_log_likelihood",
]


def _as_float_image(image):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"image must be a 2-D array, got shape {image.shape}")
    if image.size == 0:
        raise ValueError("image must not be empty")
    if not np.isfinite(image).all():
        raise ValueError("image must contain only finite values")
    return image


def _validate_rect(rect, shape):
    if len(rect) != 4:
        raise ValueError(f"rect must be (x0, y0, x1, y1), got {rect!r}")
    x0, y0, x1, y1 = (int(v) for v in rect)
    height, width = shape
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(
            f"rect {rect} must lie inside the image of shape {shape} "
            "with x0 < x1 and y0 < y1"
        )
    if (x1 - x0) < 2 or (y1 - y0) < 2:
        raise ValueError("rect must be at least 2x2 pixels")
    return x0, y0, x1, y1


def _gaussian(values, mean, variance):
    return np.exp(-0.5 * (values - mean) ** 2 / variance) / np.sqrt(
        2.0 * np.pi * variance
    )


def fit_gmm(values, n_components=2, n_iter=50, seed=0):
    """Fit a 1-D Gaussian mixture to ``values`` by EM.

    Returns a dict with ``weights``, ``means`` and ``variances``
    (numpy arrays of length ``n_components``).
    """
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        raise ValueError("cannot fit a GMM to an empty sample")
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")
    if n_components > values.size:
        raise ValueError(
            f"n_components ({n_components}) exceeds the number of "
            f"samples ({values.size})"
        )
    rng = np.random.default_rng(seed)
    quantiles = np.linspace(0.0, 1.0, n_components + 2)[1:-1]
    means = np.quantile(values, quantiles) + rng.normal(0.0, 1e-3, n_components)
    variances = np.full(n_components, max(float(np.var(values)), 1.0))
    weights = np.full(n_components, 1.0 / n_components)
    for _ in range(n_iter):
        resp = np.stack(
            [
                weights[k] * _gaussian(values, means[k], variances[k])
                for k in range(n_components)
            ],
            axis=1,
        )
        total = resp.sum(axis=1, keepdims=True)
        total[total == 0.0] = 1.0
        resp /= total
        nk = resp.sum(axis=0)
        weights = nk / values.size
        means = (resp * values[:, None]).sum(axis=0) / np.maximum(nk, 1e-12)
        diff = values[:, None] - means[None, :]
        variances = (resp * diff ** 2).sum(axis=0) / np.maximum(nk, 1e-12)
        variances = np.maximum(variances, 0.25)
    return {"weights": weights, "means": means, "variances": variances}


def gmm_negative_log_likelihood(values, gmm):
    """Per-value negative log-likelihood under a fitted GMM.

    Uses the best (lowest-cost) component per value, matching the
    hard component assignment GrabCut uses for its data term.
    """
    values = np.asarray(values, dtype=float)
    costs = np.stack(
        [
            -np.log(gmm["weights"][k])
            + 0.5 * np.log(2.0 * np.pi * gmm["variances"][k])
            + 0.5 * (values - gmm["means"][k]) ** 2 / gmm["variances"][k]
            for k in range(len(gmm["weights"]))
        ],
        axis=0,
    )
    return costs.min(axis=0)


def _icm_sweep(labels, d_fg, d_bg, smooth_weight, sweeps=5):
    """Minimise the labelling energy with iterated conditional modes."""
    labels = labels.copy()
    height, width = labels.shape
    neighbour_count = np.full(labels.shape, 4.0)
    neighbour_count[0, :] -= 1
    neighbour_count[-1, :] -= 1
    neighbour_count[:, 0] -= 1
    neighbour_count[:, -1] -= 1
    for _ in range(sweeps):
        fg_neighbours = np.zeros(labels.shape, dtype=float)
        fg_neighbours[1:, :] += labels[:-1, :]
        fg_neighbours[:-1, :] += labels[1:, :]
        fg_neighbours[:, 1:] += labels[:, :-1]
        fg_neighbours[:, :-1] += labels[:, 1:]
        bg_neighbours = neighbour_count - fg_neighbours
        cost_fg = d_fg + smooth_weight * bg_neighbours
        cost_bg = d_bg + smooth_weight * fg_neighbours
        new_labels = cost_fg < cost_bg
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
    return labels


def segment(image, rect, n_components=2, n_iter=10, smooth_weight=10.0,
            seed=0):
    """Segment the foreground inside ``rect`` (x0, y0, x1, y1).

    Returns a boolean mask of the same shape as ``image``
    (True = foreground).  Everything outside ``rect`` is always
    background.
    """
    image = _as_float_image(image)
    x0, y0, x1, y1 = _validate_rect(rect, image.shape)
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")
    if n_iter < 1:
        raise ValueError(f"n_iter must be >= 1, got {n_iter}")
    if smooth_weight < 0:
        raise ValueError(f"smooth_weight must be >= 0, got {smooth_weight}")

    labels = np.zeros(image.shape, dtype=bool)
    labels[y0:y1, x0:x1] = True
    for _ in range(n_iter):
        fg_gmm = fit_gmm(image[labels], n_components, seed=seed)
        bg_gmm = fit_gmm(image[~labels], n_components, seed=seed + 1)
        d_fg = gmm_negative_log_likelihood(image, fg_gmm)
        d_bg = gmm_negative_log_likelihood(image, bg_gmm)
        new_labels = _icm_sweep(labels, d_fg, d_bg, smooth_weight)
        # Pixels outside the rectangle can never be foreground.
        outside = np.ones(image.shape, dtype=bool)
        outside[y0:y1, x0:x1] = False
        new_labels[outside] = False
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
    return labels


def iou_score(mask, truth):
    """Intersection over union of two boolean masks."""
    mask = np.asarray(mask, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    if mask.shape != truth.shape:
        raise ValueError(
            f"mask shape {mask.shape} does not match truth shape {truth.shape}"
        )
    intersection = int(np.logical_and(mask, truth).sum())
    union = int(np.logical_or(mask, truth).sum())
    if union == 0:
        return 1.0
    return intersection / union
