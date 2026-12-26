"""Demo: Canny on a synthetic disc + rectangle scene."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from canny_edge_detector import detect_edges

def main():
    img = np.zeros((60, 80))
    yy, xx = np.mgrid[0:60, 0:80]
    img[(yy-20)**2 + (xx-25)**2 <= 12**2] = 255
    img[35:55, 50:75] = 180
    rng = np.random.default_rng(0)
    noisy = np.clip(img + rng.normal(0, 8, img.shape), 0, 255)
    edges = detect_edges(noisy, sigma=1.4, low_threshold=40, high_threshold=120)
    print(f"image {img.shape}, edge pixels: {int(edges.sum())}")
    for row in edges[::2]:
        print("".join("#" if v else "." for v in row[::2]))

if __name__ == "__main__":
    main()
