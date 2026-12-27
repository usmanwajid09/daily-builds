"""Demo: grow regions in a synthetic colour image."""
import numpy as np
try:
    from .flood_fill_region import flood_fill_region
except ImportError:
    from flood_fill_region import flood_fill_region

def main():
    rng = np.random.default_rng(0)
    img = np.ones((64, 64, 3)) * np.array([0.2, 0.3, 0.8])       # blue background
    yy, xx = np.mgrid[0:64, 0:64]
    img[(yy - 24) ** 2 + (xx - 24) ** 2 <= 14 ** 2] = [0.9, 0.2, 0.2]  # red disk
    img[44:58, 40:58] = [0.2, 0.85, 0.3]                          # green block
    img = np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1)
    for name, seed in [("red disk", (24, 24)), ("green block", (50, 48)), ("background", (2, 2))]:
        r = flood_fill_region(img, seed, tolerance=0.1)
        print(f"{name}: area={r['area']} mean_color={tuple(round(c, 3) for c in r['mean_color'])} bbox={r['bbox']}")

if __name__ == "__main__":
    main()
