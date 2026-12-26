"""Demo: Harris corners of a synthetic checkerboard / rectangle."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harris_corner_detector import detect_corners

def main():
    img = np.zeros((80, 100))
    img[15:65, 20:80] = 255          # rectangle: 4 corners
    img[35:45, 45:55] = 0            # inner hole: 4 more
    corners = detect_corners(img, min_distance=8)
    print(f"found {len(corners)} corners (expect 8 rectangle corners)")
    for y, x, r in corners:
        print(f"  corner at (y={y}, x={x}) response={r:.3e}")

if __name__ == "__main__":
    main()
