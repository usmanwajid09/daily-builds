"""Demo: segment a red disc out of a synthetic scene by HSV colour."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from color_segmentation_hsv.segmentation import (rgb_to_hsv, segment_hsv,
                                                 largest_region_bbox)


def make_scene(size=100):
    """Grey background, red disc at (30, 30) r=12, blue rectangle."""
    img = np.full((size, size, 3), 128, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    img[(yy - 30) ** 2 + (xx - 30) ** 2 <= 12 ** 2] = (220, 30, 30)
    img[60:80, 60:85] = (30, 30, 220)
    return img


def main():
    img = make_scene()
    hsv = rgb_to_hsv(img)
    print("Red disc pixel HSV: H=%.1f S=%.2f V=%.2f"
          % tuple(hsv[30, 30]))
    print("Blue rect pixel HSV: H=%.1f S=%.2f V=%.2f"
          % tuple(hsv[70, 70]))
    print("Background pixel HSV: H=%.1f S=%.2f V=%.2f"
          % tuple(hsv[0, 0]))

    mask = segment_hsv(img, hue_min=350, hue_max=10, sat_min=0.5, val_min=0.3)
    bbox = largest_region_bbox(mask)
    print("Red mask pixels: %d (%.2f%% of image)"
          % (int(mask.sum()), 100.0 * mask.mean()))
    print("Largest red region bbox (x0, y0, x1, y1, area): %s" % (bbox,))
    print("Expected disc bbox: (18, 18, 43, 43) area ~452")
    print("Bbox error vs expected: dx0=%d dy0=%d dx1=%d dy1=%d"
          % (bbox[0] - 18, bbox[1] - 18, bbox[2] - 43, bbox[3] - 43))
    # Background must be excluded: grey has saturation 0.
    assert not mask[0, 0], "background pixel wrongly in mask"
    print("Background excluded: OK")


if __name__ == "__main__":
    main()
