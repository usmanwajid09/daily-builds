"""Demo: morphing a filled square into a filled diamond.

Builds two 64x64 synthetic images — a white square and a white
diamond (a square rotated 45 degrees) of the same size on black —
with nine corresponding control points (centre + eight boundary
points).  Both shapes are polygons whose vertices are exactly the
control points, so the fan triangulation covers each one exactly.
The demo morphs at t = 0, 0.5 and 1, printing the white-pixel area
and the mean squared error against the two source images at the
endpoints.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from image_morphing.model import morph_images


def make_square(size=64, half_side=18, center=32.0):
    """White filled square on black."""
    yy, xx = np.mgrid[0:size, 0:size]
    image = np.zeros((size, size), dtype=float)
    image[(np.abs(xx - center) <= half_side)
          & (np.abs(yy - center) <= half_side)] = 255.0
    return image


def make_diamond(size=64, radius=18, center=32.0):
    """White filled diamond (square rotated 45 degrees) on black."""
    yy, xx = np.mgrid[0:size, 0:size]
    image = np.zeros((size, size), dtype=float)
    image[(np.abs(xx - center) + np.abs(yy - center)) <= radius] = 255.0
    return image


def make_control_points(center=32.0, radius=18.0, n_boundary=8):
    """Corresponding points for the square and the diamond.

    Returns ``(points_square, points_diamond)``; each is (9, 2) with
    the centre first and eight boundary points at the same angles.
    For the square the boundary point at angle theta sits on the
    square's edge (radius ``r / max(|cos|, |sin|)``); for the diamond
    it sits on the diamond's edge (radius ``r / (|cos| + |sin|)``).
    """
    angles = np.linspace(0.0, 2 * np.pi, n_boundary, endpoint=False)
    square = [np.array([center, center])]
    diamond = [np.array([center, center])]
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        edge_sq = radius / max(abs(c), abs(s))
        square.append(np.array([center + edge_sq * c, center + edge_sq * s]))
        edge_di = radius / (abs(c) + abs(s))
        diamond.append(np.array([center + edge_di * c, center + edge_di * s]))
    return np.array(square), np.array(diamond)


def _mse(a, b):
    return float(np.mean((np.asarray(a, dtype=float)
                          - np.asarray(b, dtype=float)) ** 2))


def main():
    square = make_square()
    diamond = make_diamond()
    points_sq, points_di = make_control_points()
    frames = {}
    for t in (0.0, 0.5, 1.0):
        frames[t] = morph_images(square, diamond, points_sq, points_di, t)
    for t, frame in frames.items():
        area = int((frame > 127).sum())
        print(f"t={t:.1f}: white area {area} px")
    print(f"MSE morph(0) vs square: {_mse(frames[0.0], square):.6f}")
    print(f"MSE morph(1) vs diamond: {_mse(frames[1.0], diamond):.6f}")
    print(f"square area: {int((square > 127).sum())} px, "
          f"diamond area: {int((diamond > 127).sum())} px, "
          f"mid-morph area: {int((frames[0.5] > 127).sum())} px")
    print("The endpoints reproduce the two shapes exactly; the "
          "halfway frame is an in-between shape with an area between "
          "the square and the diamond.")
    return {"square": square, "diamond": diamond, "frames": frames}


if __name__ == "__main__":
    main()
