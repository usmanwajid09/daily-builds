"""Demo: Frangi vesselness on a synthetic image.

Builds a 60x80 grayscale image — a bright horizontal vessel (a thick
line) plus a bright disc (blob) on a dark background — runs
:func:`frangi_vesselness.frangi.frangi_vesselness` over sigmas
[1.0, 2.0, 3.0], and prints the vesselness on the vessel centreline,
on the blob centre, and on the background. The vessel should score
clearly higher than the blob: a tube has one near-zero eigenvalue,
while a blob has two similar eigenvalues.
"""

import os
import sys

import numpy as np

# Allow running as `python frangi_vesselness/demo.py` from the repo root:
# the script's own directory lands on sys.path, not the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from frangi_vesselness.frangi import frangi_vesselness, vessel_mask


def make_test_image(height=60, width=80):
    """Return a synthetic image: bright vessel + bright blob on black."""
    image = np.zeros((height, width), dtype=np.float64)
    rows, cols = np.mgrid[0:height, 0:width]
    # Bright horizontal vessel: rows 28-32, cols 10-70.
    image[28:33, 10:71] = 255.0
    # Bright blob: disc centred at (15, 55), radius 8.
    image[(rows - 15) ** 2 + (cols - 55) ** 2 <= 8 ** 2] = 255.0
    return image


def main():
    image = make_test_image()
    vesselness = frangi_vesselness(image, sigmas=[1.0, 2.0, 3.0])
    # Vessel centreline: row 30, away from the ends.
    centreline = vesselness[30, 15:66].mean()
    # Blob centre: 3x3 patch around (15, 55).
    blob_centre = vesselness[14:17, 54:57].mean()
    # Background: top rows, far from both structures.
    background = vesselness[0:8, 0:8].mean()
    mask = vessel_mask(vesselness, 0.2)
    print(f"image: {image.shape[0]}x{image.shape[1]} grayscale")
    print(f"max vesselness: {vesselness.max():.4f}")
    print(f"mean vesselness on vessel centreline: {centreline:.4f}")
    print(f"mean vesselness on blob centre: {blob_centre:.4f}")
    print(f"mean vesselness on background: {background:.4f}")
    print(f"vessel pixels at threshold 0.2: {int(mask.sum())} "
          f"of {image.size}")
    return vesselness


if __name__ == "__main__":
    main()
