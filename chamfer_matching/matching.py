"""Chamfer-distance template matching.

A binary edge map is turned into a distance transform (each pixel holds
its distance to the nearest edge pixel, via a two-pass 3-4 chamfer
approximation).  A template is a small binary edge pattern; its score
at a candidate location is the mean distance-transform value under the
template's edge pixels, so a perfect alignment scores ~0 and the score
grows as the template drifts away from real edges.  The best match is
the location with the lowest score.

Only NumPy and the standard library are used.
"""

import numpy as np

INF = 1e9


def _validate_binary(array, name):
    arr = np.asarray(array)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr.astype(bool)


def distance_transform(edge_map):
    """Chamfer (3-4) distance transform of a binary edge map.

    Edge pixels (True) get distance 0; every other pixel gets its
    approximate Euclidean distance to the nearest edge pixel.  Raises
    ValueError if the map contains no edge pixels at all.
    """
    edges = _validate_binary(edge_map, "edge_map")
    if not np.any(edges):
        raise ValueError("edge_map contains no edge pixels")
    dist = np.where(edges, 0.0, INF)
    rows, cols = dist.shape
    # Forward pass: top-left to bottom-right.
    for r in range(rows):
        for c in range(cols):
            if dist[r, c] == 0.0:
                continue
            best = dist[r, c]
            if r > 0:
                best = min(best, dist[r - 1, c] + 1.0)
                if c > 0:
                    best = min(best, dist[r - 1, c - 1] + np.sqrt(2.0))
                if c < cols - 1:
                    best = min(best, dist[r - 1, c + 1] + np.sqrt(2.0))
            if c > 0:
                best = min(best, dist[r, c - 1] + 1.0)
            dist[r, c] = best
    # Backward pass: bottom-right to top-left.
    for r in range(rows - 1, -1, -1):
        for c in range(cols - 1, -1, -1):
            if dist[r, c] == 0.0:
                continue
            best = dist[r, c]
            if r < rows - 1:
                best = min(best, dist[r + 1, c] + 1.0)
                if c < cols - 1:
                    best = min(best, dist[r + 1, c + 1] + np.sqrt(2.0))
                if c > 0:
                    best = min(best, dist[r + 1, c - 1] + np.sqrt(2.0))
            if c < cols - 1:
                best = min(best, dist[r, c + 1] + 1.0)
            dist[r, c] = best
    return dist


def chamfer_distance(distance_map, template, top, left):
    """Mean distance-transform value under the template's edge pixels.

    ``distance_map`` is the output of :func:`distance_transform`,
    ``template`` is a 2D boolean edge pattern, and ``(top, left)`` is
    where the template's top-left corner is placed.  Raises ValueError
    if the template is empty, has no edge pixels, or does not fit at
    the requested location.
    """
    dist = np.asarray(distance_map, dtype=np.float64)
    if dist.ndim != 2:
        raise ValueError(f"distance_map must be 2D, got shape {dist.shape}")
    template = _validate_binary(template, "template")
    if not np.any(template):
        raise ValueError("template contains no edge pixels")
    t_rows, t_cols = template.shape
    if (
        top < 0
        or left < 0
        or top + t_rows > dist.shape[0]
        or left + t_cols > dist.shape[1]
    ):
        raise ValueError(
            f"template of shape {template.shape} does not fit in "
            f"distance map of shape {dist.shape} at ({top}, {left})"
        )
    patch = dist[top : top + t_rows, left : left + t_cols]
    return float(np.mean(patch[template]))


def find_best_match(edge_map, template):
    """Slide ``template`` over ``edge_map`` and return the best match.

    Returns ``(top, left, score, score_map)`` where ``score`` is the
    lowest chamfer distance found and ``score_map`` holds the score at
    every valid placement.  Raises ValueError if the template is
    larger than the edge map.
    """
    edges = _validate_binary(edge_map, "edge_map")
    template = _validate_binary(template, "template")
    if not np.any(template):
        raise ValueError("template contains no edge pixels")
    if template.shape[0] > edges.shape[0] or template.shape[1] > edges.shape[1]:
        raise ValueError(
            f"template of shape {template.shape} is larger than edge map "
            f"of shape {edges.shape}"
        )
    dist = distance_transform(edges)
    out_rows = edges.shape[0] - template.shape[0] + 1
    out_cols = edges.shape[1] - template.shape[1] + 1
    score_map = np.empty((out_rows, out_cols), dtype=np.float64)
    for r in range(out_rows):
        for c in range(out_cols):
            score_map[r, c] = chamfer_distance(dist, template, r, c)
    best = int(np.argmin(score_map))
    top, left = np.unravel_index(best, score_map.shape)
    return int(top), int(left), float(score_map[top, left]), score_map
