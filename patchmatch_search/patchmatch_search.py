"""PatchMatch nearest-neighbour field between two images (numpy only).

Images are float arrays in ``[0, 1]``: grayscale ``(H, W)`` or RGB
``(H, W, 3)``, with matching channel counts.  A patch is identified by
the ``(y, x)`` of its top-left corner.  For every patch position in
``source`` the algorithm finds an approximately best-matching patch
position in ``target`` -- the nearest-neighbour field (NNF), returned
as an integer array of shape ``(H - p + 1, W - p + 1, 2)`` for patch
size ``p``.

PatchMatch (Barnes et al., 2009) is fast because good matches are
coherent: it starts from random matches, then repeatedly (1)
*propagates* neighbours' matches (shifted by one pixel) and (2) tries
*random search* candidates in shrinking windows around the current
match.  A candidate is kept only if its patch distance is smaller, so
the mean distance never increases between iterations.  Keep images
small (this is a teaching implementation with Python loops).
"""

import numpy as np


def _validate_image(image, name):
    """Return ``image`` as a float64 array, or raise ``ValueError``."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"{name} must be 2-D grayscale (H, W) or 3-D RGB (H, W, 3), "
            f"got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] != 3:
        raise ValueError(
            f"{name} with 3 dimensions must have 3 channels, "
            f"got shape {arr.shape}")
    if arr.size == 0 or 0 in arr.shape:
        raise ValueError(f"{name} must not be empty, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise ValueError(
            f"{name} values must lie in [0, 1], got range "
            f"[{arr.min():.4g}, {arr.max():.4g}]")
    return arr


def _validate_pair(source, target, patch_size):
    src = _validate_image(source, "source")
    tgt = _validate_image(target, "target")
    src_channels = 1 if src.ndim == 2 else 3
    tgt_channels = 1 if tgt.ndim == 2 else 3
    if src_channels != tgt_channels:
        raise ValueError(
            f"source and target must have the same channels, got shapes "
            f"{src.shape} and {tgt.shape}")
    if isinstance(patch_size, bool) or not isinstance(
            patch_size, (int, np.integer)):
        raise ValueError(f"patch_size must be an integer, got {patch_size!r}")
    if patch_size < 1:
        raise ValueError(f"patch_size must be at least 1, got {patch_size}")
    limit = min(src.shape[0], src.shape[1], tgt.shape[0], tgt.shape[1])
    if patch_size > limit:
        raise ValueError(
            f"patch_size {patch_size} exceeds the smallest image "
            f"dimension {limit}")
    return src, tgt, int(patch_size)


def patch_distance(patch_a, patch_b):
    """Mean squared difference between two same-shaped patches."""
    a = np.asarray(patch_a, dtype=np.float64)
    b = np.asarray(patch_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(
            f"patches must have the same shape, got {a.shape} and {b.shape}")
    if a.size == 0:
        raise ValueError("patches must not be empty")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("patches must contain only finite values")
    return float(np.mean((a - b) ** 2))


def _as_work(image):
    return image[:, :, None] if image.ndim == 2 else image


def _distance_at(src, tgt, sy, sx, ty, tx, patch_size):
    a = src[sy:sy + patch_size, sx:sx + patch_size, :]
    b = tgt[ty:ty + patch_size, tx:tx + patch_size, :]
    return float(np.mean((a - b) ** 2))


def random_nnf(source_shape, target_shape, patch_size, seed=0):
    """Random NNF: uniform target positions for each source position."""
    if len(source_shape) < 2 or len(target_shape) < 2:
        raise ValueError("source_shape and target_shape need height/width")
    # Reuse pair validation on dummy flat images of the given shapes.
    _validate_pair(np.zeros(source_shape), np.zeros(target_shape), patch_size)
    rng = np.random.default_rng(seed)
    hs = source_shape[0] - patch_size + 1
    ws = source_shape[1] - patch_size + 1
    ht = target_shape[0] - patch_size + 1
    wt = target_shape[1] - patch_size + 1
    nnf = np.empty((hs, ws, 2), dtype=int)
    nnf[:, :, 0] = rng.integers(0, ht, size=(hs, ws))
    nnf[:, :, 1] = rng.integers(0, wt, size=(hs, ws))
    return nnf


def mean_patch_distance(source, target, nnf, patch_size):
    """Mean patch distance of an NNF (lower is a better match)."""
    src, tgt, patch_size = _validate_pair(source, target, patch_size)
    nnf = np.asarray(nnf)
    expected = (src.shape[0] - patch_size + 1,
                src.shape[1] - patch_size + 1, 2)
    if nnf.shape != expected:
        raise ValueError(f"nnf must have shape {expected}, got {nnf.shape}")
    ht = tgt.shape[0] - patch_size + 1
    wt = tgt.shape[1] - patch_size + 1
    if (nnf[:, :, 0].min() < 0 or nnf[:, :, 0].max() >= ht
            or nnf[:, :, 1].min() < 0 or nnf[:, :, 1].max() >= wt):
        raise ValueError("nnf contains target positions outside the target")
    src_w, tgt_w = _as_work(src), _as_work(tgt)
    total = 0.0
    for sy in range(expected[0]):
        for sx in range(expected[1]):
            total += _distance_at(src_w, tgt_w, sy, sx,
                                  int(nnf[sy, sx, 0]), int(nnf[sy, sx, 1]),
                                  patch_size)
    return total / (expected[0] * expected[1])


def patchmatch(source, target, patch_size=5, iterations=5, seed=0):
    """Compute an approximate nearest-neighbour field source -> target.

    Alternates forward scans (propagate from left/top neighbours) and
    reverse scans (right/bottom), each followed by random search with
    halving radius.  Deterministic for a given ``seed``.  Returns the
    NNF as an int array ``(Hs, Ws, 2)`` of target ``(y, x)`` positions.
    """
    src, tgt, patch_size = _validate_pair(source, target, patch_size)
    if isinstance(iterations, bool) or not isinstance(
            iterations, (int, np.integer)):
        raise ValueError(f"iterations must be an integer, got {iterations!r}")
    if iterations < 1:
        raise ValueError(f"iterations must be at least 1, got {iterations}")
    src_w, tgt_w = _as_work(src), _as_work(tgt)
    hs, ws = src.shape[0] - patch_size + 1, src.shape[1] - patch_size + 1
    ht, wt = tgt.shape[0] - patch_size + 1, tgt.shape[1] - patch_size + 1
    rng = np.random.default_rng(seed)
    nnf = np.empty((hs, ws, 2), dtype=int)
    nnf[:, :, 0] = rng.integers(0, ht, size=(hs, ws))
    nnf[:, :, 1] = rng.integers(0, wt, size=(hs, ws))
    dist = np.empty((hs, ws))
    for sy in range(hs):
        for sx in range(ws):
            dist[sy, sx] = _distance_at(src_w, tgt_w, sy, sx,
                                        nnf[sy, sx, 0], nnf[sy, sx, 1],
                                        patch_size)

    def consider(sy, sx, ty, tx):
        if 0 <= ty < ht and 0 <= tx < wt:
            d = _distance_at(src_w, tgt_w, sy, sx, ty, tx, patch_size)
            if d < dist[sy, sx]:
                dist[sy, sx] = d
                nnf[sy, sx] = (ty, tx)

    for iteration in range(int(iterations)):
        forward = iteration % 2 == 0
        y_range = range(hs) if forward else range(hs - 1, -1, -1)
        x_range = range(ws) if forward else range(ws - 1, -1, -1)
        step = 1 if forward else -1
        for sy in y_range:
            for sx in x_range:
                # Propagation from already-visited neighbours.
                if 0 <= sx - step < ws:
                    ty, tx = nnf[sy, sx - step]
                    consider(sy, sx, ty, tx + step)
                if 0 <= sy - step < hs:
                    ty, tx = nnf[sy - step, sx]
                    consider(sy, sx, ty + step, tx)
                # Random search in shrinking windows.
                radius = max(ht, wt)
                while radius >= 1:
                    ty = int(nnf[sy, sx, 0] + rng.integers(-radius, radius + 1))
                    tx = int(nnf[sy, sx, 1] + rng.integers(-radius, radius + 1))
                    consider(sy, sx, ty, tx)
                    radius //= 2
    return nnf


def reconstruct(target, nnf, patch_size, source_shape):
    """Rebuild a source-sized image by averaging matched target patches."""
    tgt = _validate_image(target, "target")
    if len(source_shape) < 2:
        raise ValueError("source_shape needs at least height and width")
    dummy = np.zeros(source_shape)
    _, _, patch_size = _validate_pair(dummy, tgt, patch_size)
    nnf = np.asarray(nnf)
    expected = (source_shape[0] - patch_size + 1,
                source_shape[1] - patch_size + 1, 2)
    if nnf.shape != expected:
        raise ValueError(f"nnf must have shape {expected}, got {nnf.shape}")
    tgt_w = _as_work(tgt)
    channels = tgt_w.shape[2]
    out = np.zeros((source_shape[0], source_shape[1], channels))
    counts = np.zeros((source_shape[0], source_shape[1], 1))
    for sy in range(expected[0]):
        for sx in range(expected[1]):
            ty, tx = int(nnf[sy, sx, 0]), int(nnf[sy, sx, 1])
            out[sy:sy + patch_size, sx:sx + patch_size, :] += \
                tgt_w[ty:ty + patch_size, tx:tx + patch_size, :]
            counts[sy:sy + patch_size, sx:sx + patch_size, :] += 1.0
    out = np.clip(out / counts, 0.0, 1.0)
    return out[:, :, 0] if tgt.ndim == 2 else out
