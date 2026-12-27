"""Template matching by normalized cross-correlation (numpy only).

Image and template are 2-D float arrays in [0, 1] (uint8 converted by
/255). NCC is invariant to affine brightness/contrast changes of a patch,
so a score near 1 means the patch matches the template up to scale+offset.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def _as_image(a, name):
    a = np.asarray(a)
    if a.ndim != 2 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array")
    if a.dtype == np.uint8:
        return a.astype(float) / 255.0
    a = a.astype(float)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must contain only finite values")
    if a.min() < 0.0 or a.max() > 1.0:
        raise ValueError(f"{name} float values must lie in [0, 1]")
    return a

def _validate(image, template):
    img, tpl = _as_image(image, "image"), _as_image(template, "template")
    if tpl.shape[0] > img.shape[0] or tpl.shape[1] > img.shape[1]:
        raise ValueError(f"template shape {tpl.shape} exceeds image shape {img.shape}")
    if tpl.size < 2 or tpl.std() < 1e-12:
        raise ValueError("template must have at least 2 pixels and non-zero variance")
    return img, tpl

def ncc_score_map(image, template):
    """NCC score in [-1, 1] for every valid top-left template position."""
    img, tpl = _validate(image, template)
    th, tw = tpl.shape
    windows = sliding_window_view(img, (th, tw))          # (H, W, th, tw)
    t = tpl - tpl.mean()
    w = windows - windows.mean(axis=(2, 3), keepdims=True)
    num = np.tensordot(w, t, axes=([2, 3], [0, 1]))
    den = np.sqrt((w ** 2).sum(axis=(2, 3)) * (t ** 2).sum())
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)

score_map = ncc_score_map

def match_template(image, template):
    """Best match as ``(row, col, score)`` of the template's top-left corner."""
    scores = ncc_score_map(image, template)
    r, c = np.unravel_index(np.argmax(scores), scores.shape)
    return int(r), int(c), float(scores[r, c])

def find_best_match(image, template):
    """Best match as a dict: row, col, score, and the full score map."""
    scores = ncc_score_map(image, template)
    r, c = np.unravel_index(np.argmax(scores), scores.shape)
    return {"row": int(r), "col": int(c), "score": float(scores[r, c]),
            "score_map": scores}

def top_matches(image, template, k=3, min_distance=5):
    """Up to ``k`` best non-overlapping matches, best first."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if min_distance < 0:
        raise ValueError("min_distance must be non-negative")
    scores = ncc_score_map(image, template).copy()
    out = []
    for _ in range(k):
        r, c = np.unravel_index(np.argmax(scores), scores.shape)
        if scores[r, c] == -np.inf:
            break
        out.append((int(r), int(c), float(scores[r, c])))
        r0, r1 = max(0, r - min_distance), r + min_distance + 1
        c0, c1 = max(0, c - min_distance), c + min_distance + 1
        scores[r0:r1, c0:c1] = -np.inf
    return out
