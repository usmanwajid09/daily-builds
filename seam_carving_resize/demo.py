"""Demo: carve a synthetic scene, check the object survives."""
import numpy as np
try:
    from .seam_carving_resize import energy_map, find_vertical_seam, resize_width
except ImportError:
    from seam_carving_resize import energy_map, find_vertical_seam, resize_width

def main():
    img = np.tile(np.linspace(0.2, 0.4, 80), (48, 1))          # smooth background
    yy, xx = np.mgrid[0:48, 0:80]
    img[(yy - 24) ** 2 + (xx - 40) ** 2 <= 12 ** 2] = 0.95    # bright disk
    seam = find_vertical_seam(energy_map(img))
    print(f"original {img.shape}, first seam columns {seam.min()}-{seam.max()} (avoids disk at cols 28-52)")
    out = resize_width(img, 56)
    print(f"carved to {out.shape}; bright pixels before={(img > 0.9).sum()} after={(out > 0.9).sum()}")

if __name__ == "__main__":
    main()
