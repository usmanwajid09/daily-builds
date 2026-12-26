"""Hough transform for straight lines, from scratch (numpy only).

Each edge pixel (x, y) votes for every (rho, theta) with
rho = x*cos(theta) + y*sin(theta). Collinear edge pixels pile their
votes into one accumulator cell, so accumulator peaks are lines.
Peaks are extracted greedily with suppression of nearby cells, so one
physical line yields one detection.
"""
import numpy as np


def _edge_points(edge_map):
    arr = np.asarray(edge_map)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"edge_map must be a non-empty 2D array, got shape {arr.shape}")
    if arr.dtype.kind not in "biu f".replace(" ", ""):
        raise ValueError(f"edge_map must be boolean or numeric, got dtype {arr.dtype}")
    if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
        raise ValueError("edge_map must contain only finite values")
    ys, xs = np.nonzero(arr)
    return xs.astype(np.float64), ys.astype(np.float64), arr.shape


def _check(name, value, lo=None, hi=None, strict_lo=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")
    if lo is not None and (value <= lo if strict_lo else value < lo):
        raise ValueError(f"{name} must be {'>' if strict_lo else '>='} {lo}, got {value}")
    if hi is not None and value > hi:
        raise ValueError(f"{name} must be <= {hi}, got {value}")
    return value


def hough_accumulator(edge_map, theta_step_deg=1.0, rho_step=1.0):
    """Vote into a (rho, theta) accumulator.

    Returns (accumulator, rhos, thetas_deg): accumulator[i, j] is the
    vote count for rho=rhos[i], theta=thetas_deg[j] (theta in [0,180)).
    """
    theta_step_deg = _check("theta_step_deg", theta_step_deg, lo=0.0, hi=180.0, strict_lo=True)
    rho_step = _check("rho_step", rho_step, lo=0.0, strict_lo=True)
    xs, ys, (h, w) = _edge_points(edge_map)
    thetas = np.arange(0.0, 180.0, theta_step_deg)
    diag = float(np.ceil(np.hypot(h, w)))
    rhos = np.arange(-diag, diag + rho_step, rho_step)
    acc = np.zeros((len(rhos), len(thetas)), dtype=np.int64)
    if len(xs) == 0:
        return acc, rhos, thetas
    theta_rad = np.radians(thetas)
    # rho_vals[p, j] for every edge point p and angle j
    rho_vals = xs[:, None] * np.cos(theta_rad)[None, :] + ys[:, None] * np.sin(theta_rad)[None, :]
    rho_idx = np.rint((rho_vals - rhos[0]) / rho_step).astype(int)
    theta_idx = np.broadcast_to(np.arange(len(thetas))[None, :], rho_idx.shape)
    valid = (rho_idx >= 0) & (rho_idx < len(rhos))
    np.add.at(acc, (rho_idx[valid], theta_idx[valid]), 1)
    return acc, rhos, thetas


def find_peaks(accumulator, rhos, thetas_deg, threshold=20,
               rho_suppression=10, theta_suppression=10, max_lines=None):
    """Greedily extract accumulator peaks >= threshold.

    Returns [(rho, theta_deg, votes), ...] strongest first; cells
    within +/-rho_suppression rho bins and +/-theta_suppression theta
    bins of an accepted peak are suppressed.
    """
    acc = np.asarray(accumulator)
    if acc.ndim != 2 or acc.size == 0:
        raise ValueError(f"accumulator must be a non-empty 2D array, got shape {acc.shape}")
    rhos = np.asarray(rhos, dtype=np.float64)
    thetas_deg = np.asarray(thetas_deg, dtype=np.float64)
    if rhos.shape != (acc.shape[0],) or thetas_deg.shape != (acc.shape[1],):
        raise ValueError(f"rhos/thetas lengths must match accumulator shape {acc.shape}, "
                         f"got {len(rhos)} and {len(thetas_deg)}")
    threshold = _check("threshold", threshold, lo=1)
    for name, v in (("rho_suppression", rho_suppression), ("theta_suppression", theta_suppression)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
            raise ValueError(f"{name} must be a non-negative integer, got {v!r}")
    if max_lines is not None and (
            isinstance(max_lines, bool) or not isinstance(max_lines, (int, np.integer)) or max_lines < 1):
        raise ValueError(f"max_lines must be a positive integer or None, got {max_lines!r}")
    work = acc.astype(np.float64).copy()
    lines = []
    while True:
        i, j = np.unravel_index(np.argmax(work), work.shape)
        votes = work[i, j]
        if votes < threshold:
            break
        lines.append((float(rhos[i]), float(thetas_deg[j]), int(votes)))
        if max_lines is not None and len(lines) >= max_lines:
            break
        i0, i1 = max(0, i - rho_suppression), min(work.shape[0], i + rho_suppression + 1)
        j0, j1 = max(0, j - theta_suppression), min(work.shape[1], j + theta_suppression + 1)
        work[i0:i1, j0:j1] = 0
    return lines


def detect_lines(edge_map, threshold=20, theta_step_deg=1.0, rho_step=1.0, max_lines=None):
    """Detect lines in a boolean edge map.

    Returns [(rho, theta_deg, votes), ...] strongest first, where the
    line is x*cos(theta) + y*sin(theta) = rho.
    """
    acc, rhos, thetas = hough_accumulator(edge_map, theta_step_deg, rho_step)
    return find_peaks(acc, rhos, thetas, threshold=threshold, max_lines=max_lines)


def line_endpoints(rho, theta_deg, width, height):
    """Clip the infinite line to the image rectangle.

    Returns ((x1, y1), (x2, y2)) float endpoints, or None if the line
    does not cross the [0,width) x [0,height) rectangle.
    """
    rho = _check("rho", rho)
    theta_deg = _check("theta_deg", theta_deg)
    for name, v in (("width", width), ("height", height)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{name} must be a positive integer, got {v!r}")
    t = np.radians(theta_deg)
    cos_t, sin_t = np.cos(t), np.sin(t)
    points = []
    if abs(sin_t) > 1e-9:  # intersect x=0 and x=width-1
        for x in (0.0, width - 1.0):
            y = (rho - x * cos_t) / sin_t
            if 0 <= y <= height - 1:
                points.append((x, y))
    if abs(cos_t) > 1e-9:  # intersect y=0 and y=height-1
        for y in (0.0, height - 1.0):
            x = (rho - y * sin_t) / cos_t
            if 0 <= x <= width - 1:
                points.append((x, y))
    unique = []
    for p in points:
        if not any(abs(p[0] - q[0]) < 1e-6 and abs(p[1] - q[1]) < 1e-6 for q in unique):
            unique.append(p)
    if len(unique) < 2:
        return None
    return unique[0], unique[1]
