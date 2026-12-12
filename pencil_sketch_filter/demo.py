"""Pencil sketch of a synthetic scene: shapes on a gradient sky."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pencil_sketch_filter.pencil_sketch_filter import (colour_pencil_sketch,
                                                       pencil_sketch)


def main():
    img = np.zeros((70, 90, 3), dtype=np.uint8)
    img[:] = np.linspace(200, 120, 70, dtype=np.uint8)[:, None, None]
    img[..., 2] = 220  # blue-ish sky
    yy, xx = np.mgrid[0:70, 0:90]
    img[(yy - 25) ** 2 + (xx - 65) ** 2 <= 120] = [240, 200, 60]   # sun
    img[45:70, 0:90] = [90, 160, 80]                               # ground
    img[30:48, 15:35] = [180, 90, 70]                              # house
    img[22:30, 12:38] = [120, 60, 50]                              # roof
    sketch = pencil_sketch(img, sigma=6)
    colour = colour_pencil_sketch(img, sigma=6)
    print(f"sketch shape={sketch.shape} mean={sketch.mean():.1f} "
          f"(255 = blank paper) min={sketch.min()} (darkest stroke)")
    print(f"flat sky corner pixel: {sketch[2, 2]}, "
          f"house edge pixel: {sketch[38, 15]}")
    print(f"colour sketch mean RGB="
          f"{colour.reshape(-1, 3).mean(axis=0).round(1).tolist()}")


if __name__ == "__main__":
    main()
