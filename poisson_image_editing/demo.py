"""Seamless cloning: paste a bright disc into a gradient background."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from poisson_image_editing.poisson_image_editing import seamless_clone


def main():
    # Target: smooth horizontal gradient. Source: textured disc on grey.
    target = np.tile(np.linspace(40, 160, 90), (70, 1))
    source = np.full((40, 40), 200.0)
    yy, xx = np.mgrid[0:40, 0:40]
    mask = (yy - 20) ** 2 + (xx - 20) ** 2 <= 15 ** 2
    source[mask] = 200 + 40 * np.sin(xx[mask] / 3.0)
    result, info = seamless_clone(source, target, mask, offset=(15, 25),
                                  tol=1e-5, return_info=True)
    naive = target.copy()
    naive[15:55, 25:65][mask] = source[mask]
    # Seam jump: mean |difference| across the mask boundary.
    placed = np.zeros_like(target, dtype=bool)
    placed[15:55, 25:65] = mask
    boundary = placed & ~np.roll(placed, 1, axis=0)
    for name, img in (("naive paste", naive), ("poisson clone", result)):
        jump = np.abs(img[boundary] - np.roll(img, 1, axis=0)[boundary]).mean()
        print(f"{name:14s} mean boundary jump = {jump:.2f} grey levels")
    print(f"solver: {info['iterations']} iterations, "
          f"final change {info['final_change']:.2e}, "
          f"{info['masked_pixels']} masked pixels")


if __name__ == "__main__":
    main()
