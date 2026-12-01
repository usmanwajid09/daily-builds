"""Multi-scale normalised cross-correlation (NCC) template matching.

Finds a template inside a larger grayscale image, allowing the
template to appear at a different scale.  The search works in two
stages:

1. For each candidate scale, the template is resampled (bilinear)
   and matched with a coarse-to-fine image pyramid: an exhaustive
   NCC search on the coarsest level, then the location is refined
   level by level inside a small window around the projected
   position.
2. The best (highest NCC) match across all scales wins.

Only numpy is used; there is no OpenCV dependency.
"""

import numpy as np

__all__ = [
    "match_template_multiscale",
    "match_template",
    "ncc_map",
    "resize_image",
    "downsample",
]


def _as_float_image(image, name="image"):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got shape {image.shape}")
    if image.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(image).all():
        raise ValueError(f"{name} must contain only finite values")
    return image


def bilinear_sample(image, xs, ys):
    """Sample ``image`` at float coordinates ``xs`` / ``ys`` (bilinear).

    Coordinates outside the image are clamped to the border.
    """
    height, width = image.shape
    xs = np.clip(np.asarray(xs, dtype=float), 0.0, width - 1.0)
    ys = np.clip(np.asarray(ys, dtype=float), 0.0, height - 1.0)
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = xs - x0
    fy = ys - y0
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def resize_image(image, scale):
    """Resize a grayscale image by ``scale`` with bilinear sampling."""
    image = _as_float_image(image)
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    height, width = image.shape
    new_h = max(1, int(round(height * scale)))
    new_w = max(1, int(round(width * scale)))
    ys = (np.arange(new_h) + 0.5) / scale - 0.5
    xs = (np.arange(new_w) + 0.5) / scale - 0.5
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    return bilinear_sample(image, grid_x, grid_y)


def downsample(image):
    """Halve an image by averaging each 2x2 block (odd rows/cols dropped)."""
    image = _as_float_image(image)
    height, width = image.shape
    if height < 2 or width < 2:
        raise ValueError(
            f"cannot downsample image of shape {image.shape}")
    h2, w2 = height // 2, width // 2
    cropped = image[: 2 * h2, : 2 * w2]
    return cropped.reshape(h2, 2, w2, 2).mean(axis=(1, 3))


def ncc_map(image, template):
    """Normalised cross-correlation of ``template`` at every position.

    Returns an array of shape ``(H - h + 1, W - w + 1)`` with values
    in [-1, 1]; 1.0 means the window matches the template exactly.
    Windows with zero variance score 0.0.
    """
    image = _as_float_image(image)
    template = _as_float_image(template, "template")
    th, tw = template.shape
    if th > image.shape[0] or tw > image.shape[1]:
        raise ValueError(
            f"template shape {template.shape} is larger than image "
            f"shape {image.shape}")
    windows = np.lib.stride_tricks.sliding_window_view(image, (th, tw))
    n = th * tw
    t_mean = template.mean()
    t_centred = template - t_mean
    t_norm = float(np.sqrt((t_centred ** 2).sum()))
    w_mean = windows.mean(axis=(2, 3), keepdims=True)
    w_centred = windows - w_mean
    w_norm = np.sqrt((w_centred ** 2).sum(axis=(2, 3)))
    numerator = (w_centred * t_centred).sum(axis=(2, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        scores = np.where(
            (w_norm == 0) | (t_norm == 0),
            0.0,
            numerator / np.maximum(w_norm * t_norm, 1e-12),
        )
    return np.clip(scores, -1.0, 1.0)


def _pyramid_search(image, template, levels=3, refine_radius=3):
    """Coarse-to-fine NCC search of one template scale.

    Returns ``(x, y, score)`` with ``(x, y)`` the top-left corner in
    the original image.
    """
    image = _as_float_image(image)
    template = _as_float_image(template, "template")
    img_levels = [image]
    tpl_levels = [template]
    while len(img_levels) < levels:
        # Only go coarser while the downsampled template stays big
        # enough for NCC to be meaningful (a 2x2 template matches
        # noise almost anywhere, which derails the coarse search).
        next_tpl = (tpl_levels[-1].shape[0] // 2,
                    tpl_levels[-1].shape[1] // 2)
        if min(next_tpl) < 5:
            break
        next_img = downsample(img_levels[-1])
        if next_img.shape[0] < next_tpl[0] or next_img.shape[1] < next_tpl[1]:
            break
        img_levels.append(next_img)
        tpl_levels.append(downsample(tpl_levels[-1]))
    # Coarsest level: exhaustive search.
    level = len(img_levels) - 1
    scores = ncc_map(img_levels[level], tpl_levels[level])
    best = np.unravel_index(np.argmax(scores), scores.shape)
    best_y, best_x = int(best[0]), int(best[1])
    best_score = float(scores[best_y, best_x])
    # Refine level by level towards full resolution.
    for level in range(len(img_levels) - 2, -1, -1):
        scores = ncc_map(img_levels[level], tpl_levels[level])
        cy, cx = 2 * best_y, 2 * best_x
        y0 = max(0, cy - refine_radius)
        y1 = min(scores.shape[0], cy + refine_radius + 1)
        x0 = max(0, cx - refine_radius)
        x1 = min(scores.shape[1], cx + refine_radius + 1)
        window = np.full(scores.shape, -np.inf)
        window[y0:y1, x0:x1] = scores[y0:y1, x0:x1]
        best = np.unravel_index(np.argmax(window), window.shape)
        best_y, best_x = int(best[0]), int(best[1])
        best_score = float(scores[best_y, best_x])
    return best_x, best_y, best_score


def match_template(image, template, levels=3):
    """Single-scale NCC match; returns ``(x, y, score)``."""
    return _pyramid_search(image, template, levels=levels)


def match_template_multiscale(image, template,
                              scales=(0.5, 0.75, 1.0, 1.5, 2.0),
                              levels=3):
    """Match ``template`` allowing it to appear at a different scale.

    Tries each factor in ``scales``, runs the pyramid NCC search for
    each, and returns a dict with ``x`` / ``y`` (top-left corner in
    the original image), ``scale`` (the winning factor), ``score``
    (NCC in [-1, 1]) and ``template_shape`` (the resampled template's
    shape at the winning scale).
    """
    image = _as_float_image(image)
    template = _as_float_image(template, "template")
    scales = tuple(float(s) for s in scales)
    if not scales:
        raise ValueError("scales must not be empty")
    if any(s <= 0 for s in scales):
        raise ValueError(f"all scales must be positive, got {scales}")
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")
    best = None
    for scale in scales:
        scaled = resize_image(template, scale)
        if scaled.shape[0] > image.shape[0] or scaled.shape[1] > image.shape[1]:
            continue
        x, y, score = _pyramid_search(image, scaled, levels=levels)
        if best is None or score > best["score"]:
            best = {"x": x, "y": y, "scale": scale, "score": score,
                    "template_shape": scaled.shape}
    if best is None:
        raise ValueError(
            "no scale fits the template inside the image; "
            f"template shape {template.shape}, image shape {image.shape}")
    return best
