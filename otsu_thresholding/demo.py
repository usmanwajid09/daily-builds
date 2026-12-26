"""Demo: Otsu on a bimodal synthetic image (dark bg, bright discs)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from otsu_thresholding import binarize, class_statistics, otsu_threshold

def main():
    rng = np.random.default_rng(1)
    img = rng.normal(40, 10, (80, 100))
    yy, xx = np.mgrid[0:80, 0:100]
    discs = ((yy-25)**2+(xx-30)**2 <= 15**2) | ((yy-55)**2+(xx-70)**2 <= 12**2)
    img[discs] = rng.normal(200, 12, discs.sum())
    img = np.clip(img, 0, 255)
    t = otsu_threshold(img)
    mask = binarize(img)
    stats = class_statistics(img)
    print(f"Otsu threshold: {t} (modes near 40 and 200)")
    print(f"foreground pixels: {int(mask.sum())} / {mask.size} "
          f"({stats['foreground']['fraction']:.1%}), true discs: {int(discs.sum())}")
    print(f"class means bg={stats['background']['mean']:.1f} fg={stats['foreground']['mean']:.1f}, "
          f"separability={stats['separability']:.3f}")

if __name__ == "__main__":
    main()
