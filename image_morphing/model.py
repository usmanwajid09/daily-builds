"""Image morphing between two shapes (numpy only).

A morph blends one image into another in two steps:

1. **Warp**: corresponding control points on the two images define
   a triangulation (a fan from the centre point by default).  For a
   morph parameter ``t`` the intermediate control points are
   ``(1 - t) * points_a + t * points_b``; each source image is
   warped onto that intermediate geometry with an affine warp per
   triangle (inverse mapping with bilinear sampling).
2. **Cross-dissolve**: the two warped images are blended as
   ``(1 - t) * warp_a + t * warp_b``.

No Delaunay triangulation is needed: the fan triangulation of an
ordered ring of boundary points plus a centre point covers the
convex region they span.  Only numpy is used; there is no OpenCV
dependency.
"""

import numpy as np

__all__ = [
    "morph_images",
    "morph_sequence",
    "warp_image",
    "fan_triangulation",
    "bilinear_sample",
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


def _as_points(points, name):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            f"{name} must be an (N, 2) array, got shape {points.shape}")
    if points.shape[0] < 4:
        raise ValueError(
            f"{name} needs at least 4 points (centre + 3 boundary), "
            f"got {points.shape[0]}")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} must contain only finite values")
    return points


def _validate_t(t):
    if not (0.0 <= t <= 1.0):
        raise ValueError(f"t must be in [0, 1], got {t}")
    return float(t)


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


def fan_triangulation(n_boundary):
    """Triangles of a fan: centre point 0 plus boundary points 1..n.

    Returns an (n, 3) int array; triangle ``i`` is
    ``(0, 1 + i, 1 + (i + 1) % n)``.
    """
    if n_boundary < 3:
        raise ValueError(
            f"need at least 3 boundary points, got {n_boundary}")
    triangles = []
    for i in range(n_boundary):
        triangles.append((0, 1 + i, 1 + (i + 1) % n_boundary))
    return np.array(triangles, dtype=int)


def warp_image(image, src_points, dst_points, triangles=None):
    """Warp ``image`` from ``src_points`` geometry to ``dst_points`` geometry.

    For every output pixel inside a destination triangle, the source
    position is found by barycentric interpolation of the matching
    source triangle and sampled bilinearly.  Pixels outside all
    triangles stay 0.
    """
    image = _as_float_image(image)
    src_points = _as_points(src_points, "src_points")
    dst_points = _as_points(dst_points, "dst_points")
    if src_points.shape != dst_points.shape:
        raise ValueError(
            f"src_points shape {src_points.shape} does not match "
            f"dst_points shape {dst_points.shape}")
    n_boundary = src_points.shape[0] - 1
    if triangles is None:
        triangles = fan_triangulation(n_boundary)
    triangles = np.asarray(triangles, dtype=int)
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(
            f"triangles must be an (M, 3) array, got shape {triangles.shape}")
    if triangles.min() < 0 or triangles.max() >= src_points.shape[0]:
        raise ValueError("triangle indices are out of range for the points")

    height, width = image.shape
    yy, xx = np.mgrid[0:height, 0:width]
    xs = xx.astype(float)
    ys = yy.astype(float)
    warped = np.zeros((height, width), dtype=float)
    filled = np.zeros((height, width), dtype=bool)
    for tri in triangles:
        d0, d1, d2 = dst_points[tri[0]], dst_points[tri[1]], dst_points[tri[2]]
        s0, s1, s2 = src_points[tri[0]], src_points[tri[1]], src_points[tri[2]]
        denom = (d1[1] - d2[1]) * (d0[0] - d2[0]) \
            + (d2[0] - d1[0]) * (d0[1] - d2[1])
        if abs(denom) < 1e-12:
            continue  # degenerate destination triangle
        w0 = ((d1[1] - d2[1]) * (xs - d2[0])
              + (d2[0] - d1[0]) * (ys - d2[1])) / denom
        w1 = ((d2[1] - d0[1]) * (xs - d2[0])
              + (d0[0] - d2[0]) * (ys - d2[1])) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & ~filled
        if not inside.any():
            continue
        src_x = w0 * s0[0] + w1 * s1[0] + w2 * s2[0]
        src_y = w0 * s0[1] + w1 * s1[1] + w2 * s2[1]
        warped[inside] = bilinear_sample(image, src_x[inside], src_y[inside])
        filled |= inside
    return warped


def morph_images(image_a, image_b, points_a, points_b, t, triangles=None):
    """Morph ``image_a`` into ``image_b`` at parameter ``t`` in [0, 1].

    At ``t = 0`` the result is ``image_a`` (inside the triangulated
    region), at ``t = 1`` it is ``image_b``; in between, both images
    are warped to the interpolated control-point geometry and
    cross-dissolved.  ``points_a`` / ``points_b`` are corresponding
    control points (first point = centre, the rest = ordered
    boundary points).
    """
    image_a = _as_float_image(image_a, "image_a")
    image_b = _as_float_image(image_b, "image_b")
    if image_a.shape != image_b.shape:
        raise ValueError(
            f"image shapes differ: {image_a.shape} vs {image_b.shape}")
    points_a = _as_points(points_a, "points_a")
    points_b = _as_points(points_b, "points_b")
    if points_a.shape != points_b.shape:
        raise ValueError(
            f"points_a shape {points_a.shape} does not match points_b "
            f"shape {points_b.shape}")
    t = _validate_t(t)
    mid = (1.0 - t) * points_a + t * points_b
    warp_a = warp_image(image_a, points_a, mid, triangles)
    warp_b = warp_image(image_b, points_b, mid, triangles)
    return (1.0 - t) * warp_a + t * warp_b


def morph_sequence(image_a, image_b, points_a, points_b, n_frames=5,
                   triangles=None):
    """Return ``n_frames`` morph frames from ``t = 0`` to ``t = 1``."""
    if n_frames < 2:
        raise ValueError(f"n_frames must be >= 2, got {n_frames}")
    ts = np.linspace(0.0, 1.0, n_frames)
    return [morph_images(image_a, image_b, points_a, points_b, float(t),
                         triangles) for t in ts]
